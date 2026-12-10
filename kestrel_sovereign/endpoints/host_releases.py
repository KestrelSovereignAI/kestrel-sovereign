"""Sovereign host door for what a fleet has not released automatically (#4328).

Two things a fleet never releases on its own: every resource of an agent
whose storage close failed (its retirement can never be confirmed, so its
refund, runtime removal and name stay held), and a delegated refund
obligation an operator must decide (a hold, or a record a crash left behind).
``/health/detailed`` names both under its ``agent_resource_releases`` check.
These routes are where an operator acts on them; each calls the one
``AgentManager`` method that owns that decision. The manager is the one
health reports (``host_release_manager``): a fleet's, or on a standalone
server the manager its root's Spawn feature owns for the root's spawn tree.

Sovereign-only. Each route names the sovereign first, so a refusal is never a
probe of what is held, and logs the actor and the reason it was given.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from kestrel_sovereign.api_errors import ApiHTTPException
from kestrel_sovereign.endpoints.agent_helpers import sovereign_actor_id
from kestrel_sovereign.multi_agent.agent_release import host_release_manager
from kestrel_sovereign.spawn.delegated_obligations import (
    DelegatedObligationStoreError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/host", tags=["host"])

_MAX_REASON_LENGTH = 1024
_MAX_IDENTIFIER_LENGTH = 512


class OperatorReleaseBody(BaseModel):
    """Why the operator releases what the fleet held."""

    model_config = ConfigDict(extra="forbid")

    reason: Annotated[str, Field(min_length=1, max_length=_MAX_REASON_LENGTH)]

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must contain non-whitespace text")
        return value


class ResolveObligationBody(OperatorReleaseBody):
    """One delegated refund obligation, by its key, reconciled outside core."""

    allocation_id: Annotated[
        str, Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)
    ]
    creditor_agent_id: Annotated[
        str, Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)
    ]

    @field_validator("allocation_id", "creditor_agent_id")
    @classmethod
    def validate_key(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must contain non-whitespace text")
        return value


class SettleObligationsBody(OperatorReleaseBody):
    """The live creditor, by its routed name, whose ``open`` obligations to retry."""

    creditor: Annotated[str, Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)]

    @field_validator("creditor")
    @classmethod
    def validate_creditor(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must contain non-whitespace text")
        return value


def _agent_manager(request: Request):
    manager = host_release_manager(request.app.state)
    if manager is None:
        raise ApiHTTPException(
            status_code=503,
            code="agent_manager_unavailable",
            message=(
                "No agent manager holds releases on this host: no fleet "
                "manager, and no standalone spawn tree."
            ),
        )
    return manager


def _obligations_unavailable(error: DelegatedObligationStoreError) -> ApiHTTPException:
    return ApiHTTPException(
        status_code=503,
        code="delegated_obligations_unavailable",
        message=f"The delegated refund obligations cannot be read: {error}",
    )


@router.post("/releases/failed-storage/{name}")
async def release_after_failed_storage_retirement(
    request: Request, response: Response, name: str, body: OperatorReleaseBody,
):
    """Release an agent whose storage close failed (rv-4328-2).

    Nothing of that agent is released automatically. This runs its
    registered release once (its refund, its runtime removal) and lets its
    name go. 404 when ``name`` has no failed storage close.
    """
    actor_id = sovereign_actor_id(request)
    response.headers["Cache-Control"] = "private, no-store"
    manager = _agent_manager(request)
    if not manager.release_after_failed_storage_retirement(name):
        raise ApiHTTPException(
            status_code=404,
            code="failed_storage_retirement_not_found",
            message=f"Agent '{name}' has no failed storage close to release.",
        )
    logger.warning(
        "Operator %s released agent %r after its storage close failed: %s",
        actor_id, name, body.reason,
    )
    return {"agent": name, "released": True}


@router.post("/delegated-obligations/resolve")
async def resolve_delegated_obligation(
    request: Request, response: Response, body: ResolveObligationBody,
):
    """Drop one delegated refund obligation an operator reconciled.

    For a hold core never retries, and for the record a crash left while the
    refund was deferred (it has no amount, so nothing can settle it). Use it
    only once the creditor wallet's own record of the allocation has been
    reconciled. 404 when no such obligation is recorded.
    """
    actor_id = sovereign_actor_id(request)
    response.headers["Cache-Control"] = "private, no-store"
    manager = _agent_manager(request)
    try:
        resolved = await manager.resolve_delegated_obligation(
            body.allocation_id, body.creditor_agent_id,
        )
    except DelegatedObligationStoreError as error:
        raise _obligations_unavailable(error) from error
    if not resolved:
        raise ApiHTTPException(
            status_code=404,
            code="delegated_obligation_not_found",
            message="No such delegated refund obligation is recorded.",
        )
    logger.warning(
        "Operator %s resolved delegated refund obligation %s owed to %s: %s",
        actor_id, body.allocation_id, body.creditor_agent_id, body.reason,
    )
    return {
        "allocation_id": body.allocation_id,
        "creditor_agent_id": body.creditor_agent_id,
        "resolved": True,
    }


@router.post("/delegated-obligations/settle")
async def settle_open_delegated_obligations(
    request: Request, response: Response, body: SettleObligationsBody,
):
    """Run one settlement pass (trigger ``operator``) for a live creditor.

    It covers every obligation owed to the creditor and, leaf-first, those
    owed to their debtors (ct-4328-3 Part C). Each one not in
    operator_conflict_hold starts again at the creditor wallet's status read,
    so a refund already paid is never paid again; one passed less than the
    minimum interval ago is skipped. 409 when the creditor is not live with
    its wallet: a refund is never paid elsewhere.
    """
    actor_id = sovereign_actor_id(request)
    response.headers["Cache-Control"] = "private, no-store"
    manager = _agent_manager(request)
    try:
        settlement_pass = await manager.settle_open_delegated_obligations(body.creditor)
    except DelegatedObligationStoreError as error:
        raise _obligations_unavailable(error) from error
    except ValueError as error:
        raise ApiHTTPException(
            status_code=409,
            code="delegated_creditor_not_live",
            message=str(error),
        ) from error
    logger.warning(
        "Operator %s ran settlement pass %s for %r over %d obligation(s): %s",
        actor_id, settlement_pass.record.pass_id, body.creditor,
        settlement_pass.record.obligations, body.reason,
    )
    return {
        "creditor": body.creditor,
        "pass": {
            "pass_id": settlement_pass.record.pass_id,
            "trigger": settlement_pass.record.trigger,
            "obligations": settlement_pass.record.obligations,
            "read_unavailable": settlement_pass.record.read_unavailable,
        },
        "settlements": [result.to_payload() for result in settlement_pass.results],
    }
