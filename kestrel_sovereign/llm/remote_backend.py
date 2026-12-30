"""Readiness-gated private inference routing for :class:`LLMService`.

Provider packages own infrastructure.  Core accepts only a validated SDK
lease, keeps its route credentials in memory, and drains in-flight calls before
the provider is allowed to release capacity.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import openai
from kestrel_sdk.llm import (
    InferenceInputModality,
    InferenceLease,
    InferenceLeaseState,
    InferencePrivacy,
)
from kestrel_sdk.llm.types import BackendType

from kestrel_sovereign._async_ownership import await_owned_task
from .lifecycle import harvest_llm_close_task, llm_close_observation_control, start_llm_close_task
from .retry import is_provider_bad_request, mark_request_rejected
from kestrel_sovereign.execution_custody import (
    await_execution_work, bind_execution_custody_snapshot,
    current_execution_custody, execution_terminal_error,
)

from kestrel_sovereign.kestrel_config.constants import (
    HTTP_TIMEOUT_MEDIUM,
)

logger = logging.getLogger(__name__)

InferenceLeaseTouch = Callable[[str], Awaitable[InferenceLease]]

# The OpenAI client requires a non-empty value even for deliberately
# unauthenticated private-network endpoints. A provider-supplied Authorization
# header in ``default_headers`` overrides the SDK-generated bearer value.
_OPENAI_UNAUTHENTICATED_SENTINEL = "kestrel-private-route"
_MANAGED_REMOTE_FAILURE_MESSAGE = (
    "private inference route failed; no cloud fallback was attempted"
)
_MANAGED_REMOTE_REJECTED_MESSAGE = (
    "private inference route rejected the request; no cloud fallback was attempted"
)

# The provider name every call on the lease route is dispatched and recorded
# under.
REMOTE_ROUTE_NAME = "remote_gpu"

# The route-capabilities key that carries a lease's statement about images to
# the strict image gate (#4698): the value of :func:`lease_accepts_image` for
# the READY lease the call pinned.
LEASE_IMAGE_STATEMENT = "lease_image_statement"

# What ``get_backend_status()["lease_vision_statement"]`` reports (#4698,
# rv-4698-1 item 5 and rv-4698-2 item 3): a fixed value, never provider text.
LEASE_VISION_NO_LEASE = "no_lease"
LEASE_VISION_NOT_REQUESTED = "not_requested"
LEASE_VISION_ADMITS = "admits"
LEASE_VISION_UNSTATED = "unstated"
LEASE_VISION_CONTRADICTS_REQUEST = "contradicts_request"


def lease_accepts_image(lease: InferenceLease) -> bool | None:
    """What ``lease``'s provider stated about the served model taking images.

    ``True`` or ``False`` from the SDK's model statement, read only on a lease
    that is exactly the SDK's :class:`InferenceLease`; ``None`` when the
    provider stated nothing, or the lease is any other type (rv-4698-1). The
    statement's ``basis`` is recorded with the lease and never weighed.
    """
    if type(lease) is not InferenceLease:
        return None
    return lease.accepts_input(InferenceInputModality.IMAGE)


@dataclass(frozen=True)
class RemoteRouteSnapshot:
    """One in-flight reference to the active route.

    ``accepts_image`` is :func:`lease_accepts_image` for the READY lease the
    call pinned, after its renewal, so a READY lease that no longer states the
    model takes images admits none (rv-4698-1 item 7).
    """

    lease_id: str
    model: str
    client: openai.AsyncOpenAI
    adapter: Any
    capabilities: frozenset[str]
    accepts_image: bool | None


class RemoteBackendMixin:
    """Mixin implementing the single remote-route state in ``LLMService``."""

    _managed_remote_failure_message = _MANAGED_REMOTE_FAILURE_MESSAGE

    async def _close_remote_client(
        self,
        client: openai.AsyncOpenAI,
        *,
        lease_id: str,
    ) -> None:
        """Close one route client without surfacing provider secret details."""

        # Cancellation must not destroy the native close. The outer lifecycle
        # owns its bounded admission; this dependency owns physical retirement.
        key = ("client", id(client))
        owner = start_llm_close_task(self, key, client.close, resource=client)
        outcome = await await_owned_task(owner) if owner is not None else None
        if owner is not None:
            harvest_llm_close_task(self, key, owner, observation_error=llm_close_observation_control(outcome))
        terminal = execution_terminal_error(
            vars(self).get("_llm_close_control"),
            outcome.error if outcome is not None else None,
            outcome.cancellation if outcome is not None else None,
            retain_originals=True, isolate_control_originals=True,
        )
        if terminal is not None:
            raise terminal
        # Successful rotations need no permanent per-client tombstones. Native
        # uncertainty instead retains its fixed disposition in the same host
        # registry, and further route activation is denied below.
        vars(self).get("_llm_close_tasks", {}).pop(key, None)

    def switch_backend(self, backend: BackendType, config: Any = None) -> None:
        """Switch ordinary backends; direct remote configuration is retired."""

        from .service import LLMServiceError

        if backend is BackendType.REMOTE_GPU:
            raise LLMServiceError(
                "Direct remote GPU configuration is retired; acquire a validated "
                "inference lease through an installed provider"
            )
        if config is not None:
            raise LLMServiceError("backend configuration is not accepted here")
        if self._remote_lease is not None:
            raise LLMServiceError(
                "release the active inference lease before switching backends"
            )
        self._backend = backend
        logger.info("LLMService switched to %s backend", backend.value)

    async def activate_inference_lease(
        self,
        lease: InferenceLease,
        *,
        capabilities: Sequence[str] = (),
        touch_lease: InferenceLeaseTouch,
    ) -> None:
        """Atomically activate a ready, OpenAI-compatible private route."""

        from .service import LLMServiceError

        if lease.state is not InferenceLeaseState.READY or lease.route is None:
            raise LLMServiceError("only a ready inference lease can be activated")
        if lease.route.protocol != "openai":
            raise LLMServiceError(
                f"unsupported inference route protocol {lease.route.protocol!r}"
            )
        if (
            lease.privacy is InferencePrivacy.AUTHENTICATED_ENDPOINT
            and lease.route.api_key is None
            and not lease.route.secret_headers
        ):
            raise LLMServiceError(
                "authenticated inference route did not provide credentials"
            )

        endpoint = lease.route.endpoint.get_secret_value().rstrip("/")
        api_key = (
            lease.route.api_key.get_secret_value()
            if lease.route.api_key is not None
            else _OPENAI_UNAUTHENTICATED_SENTINEL
        )
        headers = {
            name: value.get_secret_value()
            for name, value in lease.route.secret_headers.items()
        }
        if len({name.casefold() for name in headers}) != len(headers):
            raise LLMServiceError(
                "inference route contains duplicate case-insensitive headers"
            )

        # A READY status poll normally returns the same host-only route with a
        # fresher expiry/telemetry snapshot. Refresh that metadata in place so
        # routine polling never drains live calls or rebuilds the OpenAI client.
        # Signed URL or credential rotation still takes the drain-and-swap path
        # below because its route material differs.
        route_material = (
            lease.route.endpoint.get_secret_value(),
            (
                lease.route.api_key.get_secret_value()
                if lease.route.api_key is not None
                else None
            ),
            tuple(
                sorted(
                    (name, value.get_secret_value())
                    for name, value in lease.route.secret_headers.items()
                )
            ),
        )
        async with self._remote_route_condition:
            terminal = execution_terminal_error(vars(self).get("_llm_close_control"))
            if terminal is not None:
                raise terminal
            if self._remote_route_closed:
                # ``close()`` has already drained this route and will not run
                # again. Building a client here would leak it and would restore
                # a route the host has finished tearing down.
                raise LLMServiceError(
                    "LLM service is shutting down; the private inference route "
                    "cannot be activated"
                )
            active = self._remote_lease
            if active is not None and not self._remote_accepting:
                raise LLMServiceError("private inference route is draining; release it first")
            if active is not None and active.lease_id == lease.lease_id:
                active_route = active.route
                active_material = (
                    (
                        active_route.endpoint.get_secret_value(),
                        (
                            active_route.api_key.get_secret_value()
                            if active_route.api_key is not None
                            else None
                        ),
                        tuple(
                            sorted(
                                (name, value.get_secret_value())
                                for name, value in active_route.secret_headers.items()
                            )
                        ),
                    )
                    if active_route is not None
                    else None
                )
                if (
                    active_material == route_material
                    and self._remote_accepting
                    and self._remote_client is not None
                    and self._backend is BackendType.REMOTE_GPU
                ):
                    self._remote_lease = lease
                    self._remote_capabilities = frozenset(capabilities)
                    self._remote_touch_lease = touch_lease
                    return

        client = openai.AsyncOpenAI(
            base_url=endpoint,
            api_key=api_key,
            default_headers=headers or None,
            timeout=HTTP_TIMEOUT_MEDIUM,
            max_retries=0,
        )

        old_client: openai.AsyncOpenAI | None = None
        activation_error: str | None = None
        published = False
        try:
            async with self._remote_route_condition:
                if vars(self).get("_llm_close_control") is not None:
                    activation_error = "native client retirement requires reconciliation"
                elif self._remote_route_closed:
                    # ``close()`` won the race while this client was being built.
                    # Fall through so the new client is closed rather than leaked.
                    activation_error = (
                        "LLM service is shutting down; the private inference route "
                        "cannot be activated"
                    )
                elif self._remote_lease is not None:
                    if not self._remote_accepting:
                        activation_error = "private inference route is draining; release it first"
                    elif self._remote_lease.lease_id != lease.lease_id:
                        activation_error = (
                            "another inference lease is already active; release it first"
                        )
                    else:
                        # READY reconciliation can rotate signed URLs or auth
                        # material. Drain snapshots pinned to the prior client,
                        # then replace it atomically with the refreshed route.
                        self._remote_accepting = False
                        try:
                            async with asyncio.timeout(HTTP_TIMEOUT_MEDIUM):
                                while self._remote_inflight:
                                    await self._remote_route_condition.wait()
                        except TimeoutError:
                            self._remote_accepting = (
                                not self._remote_route_closed
                                and vars(self).get("_llm_close_control") is None
                            )
                            activation_error = (
                                "timed out refreshing the active private inference route"
                            )
                        else:
                            old_client = self._remote_client
                if activation_error is None and (
                    self._remote_route_closed
                    or vars(self).get("_llm_close_control") is not None
                ):
                    # The native drain awaited above can outlive shutdown.
                    # Retire this same unpublished client, never republish it.
                    activation_error = (
                        "LLM service is shutting down; the private inference route "
                        "cannot be activated"
                    )
                if activation_error is None:
                    self._remote_lease = lease
                    self._remote_client = client
                    self._remote_capabilities = frozenset(capabilities)
                    self._remote_touch_lease = touch_lease
                    self._remote_accepting = True
                    self._backend = BackendType.REMOTE_GPU
                    self._last_remote_error = None
                    published = True
        except BaseException as activation_failure:
            # Construction precedes the condition/drain awaits. Cancellation
            # there must retire the unpublished client through the SAME native
            # close owner; the pinned old route remains fail-closed and owned.
            if not published:
                try:
                    await self._close_remote_client(client, lease_id=lease.lease_id)
                except BaseException as close_failure:
                    raise execution_terminal_error(
                        activation_failure, close_failure, retain_originals=True,
                        isolate_control_originals=True,
                    )
            raise

        if activation_error is not None:
            await self._close_remote_client(client, lease_id=lease.lease_id)
            raise LLMServiceError(activation_error)
        if old_client is not None:
            await self._close_remote_client(old_client, lease_id=lease.lease_id)
        logger.info(
            "Activated private inference lease %s from provider %s",
            lease.lease_id,
            lease.provider_name,
        )

    async def deactivate_inference_lease(
        self,
        lease_id: str,
        *,
        require_active: bool = True,
    ) -> None:
        """Stop new calls, drain existing calls, then forget route secrets."""

        from .service import LLMServiceError

        client: openai.AsyncOpenAI | None = None
        async with self._remote_route_condition:
            active = self._remote_lease
            if active is None:
                if require_active:
                    raise LLMServiceError("inference lease is not active")
                return
            if active.lease_id != lease_id:
                if require_active:
                    raise LLMServiceError(
                        "another inference lease owns the active route"
                    )
                return

            self._remote_accepting = False
            self._backend = self._default_backend
            try:
                # Terminal host cleanup is already a retained lifecycle owner:
                # it must drain through physical client close, not time out and
                # leave that dependency unowned. Public release stays bounded.
                async with asyncio.timeout(None if self._remote_route_closed else HTTP_TIMEOUT_MEDIUM):
                    while self._remote_inflight:
                        await self._remote_route_condition.wait()
            except TimeoutError as exc:
                raise LLMServiceError(
                    "timed out draining the active private inference route; "
                    "provider release was not attempted"
                ) from exc

            client = self._remote_client
            if client is not None:
                await self._close_remote_client(client, lease_id=lease_id)
            self._remote_client = None
            self._remote_lease = None
            self._remote_capabilities = frozenset()
            self._remote_touch_lease = None
            self._remote_route_epoch += 1

        logger.info("Deactivated private inference lease %s", lease_id)

    def _selected_remote_lease(
        self, *, force_local_only: bool, model_override: str | None,
    ) -> InferenceLease | None:
        lease = getattr(self, "_remote_lease", None)
        if lease is not None and not force_local_only and self._remote_first_allowed(model_override):
            return lease
        return None

    @asynccontextmanager
    async def _remote_route_attempt(
        self,
        *,
        force_local_only: bool,
        model_override: str | None,
        required_capabilities: Sequence[str] = (),
    ) -> AsyncIterator[RemoteRouteSnapshot | None]:
        """Pin an active route for one call so release cannot race it.

        The call's ``model_override`` is admitted by the host's provider policy
        first, before the lease is read, so every entry point that may take the
        lease route refuses a refused override before any adapter runs, lease
        or none (#2652).
        """

        from .service import LLMServiceError

        self._admit_call_override(model_override)

        snapshot: RemoteRouteSnapshot | None = None
        selected_lease_id: str | None = None
        touch_lease: InferenceLeaseTouch | None = None
        selected_route_epoch: int | None = None
        captured = current_execution_custody(self)
        async with self._remote_route_condition:
            lease = self._selected_remote_lease(
                force_local_only=force_local_only, model_override=model_override,
            )
            client = self._remote_client
            if lease is not None:
                from ..services.sponsor_dispatch import DispatchDenied, current_dispatch

                if current_dispatch() is not None:
                    raise DispatchDenied("Remote leases have no sponsor spending bound")
                if (
                    self._backend is not BackendType.REMOTE_GPU
                    or not self._remote_accepting
                    or client is None
                ):
                    raise LLMServiceError(
                        "private inference route is draining or unavailable; no "
                        "cloud fallback was attempted"
                    )
                missing = set(required_capabilities).difference(
                    self._remote_capabilities
                )
                if missing:
                    names = ", ".join(sorted(missing))
                    raise LLMServiceError(
                        f"private inference lease lacks required capabilities: {names}"
                    )
                if datetime.now(UTC) >= lease.expires_at:
                    self._remote_accepting = False
                    raise LLMServiceError(
                        "private inference lease expired; reconcile or release it "
                        "before another LLM request"
                    )
                touch_lease = self._remote_touch_lease
                if touch_lease is None:
                    raise LLMServiceError(
                        "private inference route has no idle-deadline renewal "
                        "handler; no cloud fallback was attempted"
                    )
                selected_lease_id = lease.lease_id
                selected_route_epoch = self._remote_route_epoch

        if selected_lease_id is not None:
            assert touch_lease is not None
            assert selected_route_epoch is not None
            touched: InferenceLease | None = None
            try:
                with bind_execution_custody_snapshot(captured):
                    touched = await await_execution_work(
                        self, lambda: touch_lease(selected_lease_id),
                    )
            except Exception as exc:  # noqa: BLE001 - provider boundary
                self._raise_managed_remote_failure(exc)
            if (
                not isinstance(touched, InferenceLease)
                or touched.lease_id != selected_lease_id
                or touched.state is not InferenceLeaseState.READY
            ):
                raise LLMServiceError(
                    "private inference lease is no longer ready; no cloud "
                    "fallback was attempted"
                )

            # Touch runs outside the route condition because it may refresh
            # credentials through ``activate_inference_lease``. Re-check every
            # invariant before pinning: an owner release may have won the race
            # after touch completed, in which case this call fails closed.
            async with self._remote_route_condition:
                lease = self._remote_lease
                client = self._remote_client
                if self._remote_route_epoch != selected_route_epoch:
                    # The route was torn down while this call was renewing.
                    # Comparing observable state is not enough: ``touch`` ends
                    # in ``activate_inference_lease`` for a READY lease, which
                    # rebuilds a route that looks identical to the one that was
                    # just deactivated - including after ``close()`` has already
                    # drained and returned. Refuse rather than resurrect it.
                    raise LLMServiceError(
                        "private inference route was released during renewal; no "
                        "cloud fallback was attempted"
                    )
                if (
                    lease is None
                    or lease.lease_id != selected_lease_id
                    or self._backend is not BackendType.REMOTE_GPU
                    or not self._remote_accepting
                    or client is None
                ):
                    raise LLMServiceError(
                        "private inference route is draining or unavailable; no "
                        "cloud fallback was attempted"
                    )
                if datetime.now(UTC) >= lease.expires_at:
                    self._remote_accepting = False
                    raise LLMServiceError(
                        "private inference lease expired during renewal; no cloud "
                        "fallback was attempted"
                    )
                self._remote_inflight += 1
                snapshot = RemoteRouteSnapshot(
                    lease_id=lease.lease_id,
                    model=lease.model,
                    client=client,
                    adapter=self._remote_adapter,
                    capabilities=self._remote_capabilities,
                    accepts_image=lease_accepts_image(lease),
                )
        try:
            yield snapshot
        finally:
            if snapshot is not None:
                async with self._remote_route_condition:
                    self._remote_inflight -= 1
                    if self._remote_inflight == 0:
                        self._remote_route_condition.notify_all()

    def _raise_managed_remote_failure(
        self, exc: BaseException, *, report_rejection: bool = False,
    ) -> None:
        """Record a safe category and fail closed without provider fallback.

        A strict visual refusal is raised as itself, so its caller sees the
        enumerated reason, not this route's generic failure (#3712,
        rv-3712-3). So is a refusal because the host cannot write the
        attempt's record (#4699), which says nothing about the lease. Every
        other error becomes that generic failure, except that a caller passing
        ``report_rejection`` has a provider's 400 (as
        :func:`~kestrel_sovereign.llm.retry.is_provider_bad_request` reads it)
        raised as the marked rejection instead (rv-4714-1, #4698). Only
        ``generate_with_messages``' lease attempt passes it; the streaming
        lease paths and ``generate`` stay the generic failure.
        """

        from .service import (
            AttributionRecordRefused,
            LLMServiceError,
            VisionAdmissionRefused,
        )

        if isinstance(exc, VisionAdmissionRefused):
            self._last_remote_error = "vision_admission_refused"
            raise exc
        if isinstance(exc, AttributionRecordRefused):
            # The host's record store refused it, not the lease (#4699).
            raise exc
        self._last_remote_error = type(exc).__name__
        if report_rejection and is_provider_bad_request(exc):
            raise mark_request_rejected(LLMServiceError(_MANAGED_REMOTE_REJECTED_MESSAGE)) from exc
        raise LLMServiceError(self._managed_remote_failure_message) from exc

    def get_backend_status(self) -> dict[str, Any]:
        """Return credential- and endpoint-free route status."""

        lease = self._remote_lease
        return {
            "current_backend": self._backend.value,
            "default_backend": self._default_backend.value,
            "remote_active": bool(lease and self._remote_accepting),
            "remote_metadata": lease.to_public_dict() if lease else None,
            "last_remote_error": self._last_remote_error,
            "lease_vision_statement": self._lease_vision_statement(lease),
        }

    def _lease_vision_statement(self, lease: InferenceLease | None) -> str:
        """Whether the active lease's statement admits the vision it was asked for.

        A vision request whose lease states the served model takes no images
        shows here as ``contradicts_request``, while the lease stays valid:
        it still serves text, and the billed capacity is not stranded
        (rv-4698-1 item 5).
        """
        if lease is None:
            return LEASE_VISION_NO_LEASE
        if "vision" not in self._remote_capabilities:
            return LEASE_VISION_NOT_REQUESTED
        accepts = lease_accepts_image(lease)
        if accepts is None:
            return LEASE_VISION_UNSTATED
        return LEASE_VISION_ADMITS if accepts else LEASE_VISION_CONTRADICTS_REQUEST


__all__ = [
    "BackendType",
    "InferenceLeaseTouch",
    "LEASE_IMAGE_STATEMENT",
    "RemoteBackendMixin",
    "RemoteRouteSnapshot",
    "lease_accepts_image",
]
