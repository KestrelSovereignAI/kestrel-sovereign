"""Sovereign host door for delegated refund obligations (#4328).

A fleet never settles on its own a delegated refund obligation an operator
must decide: one in ``operator_conflict_hold``, or the record a refund the
release gate held left behind (it has no amount until the debtor's release
runs again). ``/health/detailed`` names them under its
``agent_resource_releases`` check. These routes are where an operator acts on
them; each calls the one ``AgentManager`` method that owns that decision.

They act on the fleet's agent manager only. A standalone root's spawn tree
creates no obligations (it refuses budgeted spawns); its operator surface is
#4413.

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
from kestrel_sovereign.spawn.delegated_obligations import (
    DelegatedObligationStoreError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/host", tags=["host"])

_MAX_REASON_LENGTH = 1024
_MAX_IDENTIFIER_LENGTH = 512


class OperatorReasonBody(BaseModel):
    """Why the operator acts on what the fleet held."""

    model_config = ConfigDict(extra="forbid")

    reason: Annotated[str, Field(min_length=1, max_length=_MAX_REASON_LENGTH)]

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must contain non-whitespace text")
        return value


class ResolveObligationBody(OperatorReasonBody):
    """One delegated refund obligation, by its key, reconciled outside core."""

    allocation_id: Annotated[str, Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)]
    creditor_agent_id: Annotated[
        str, Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)
    ]

    @field_validator("allocation_id", "creditor_agent_id")
    @classmethod
    def validate_key(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must contain non-whitespace text")
        return value


class SettleObligationsBody(OperatorReasonBody):
    """The live creditor, by its routed name, whose obligations to retry."""

    creditor: Annotated[str, Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)]

    @field_validator("creditor")
    @classmethod
    def validate_creditor(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must contain non-whitespace text")
        return value


def _agent_manager(request: Request):
    manager = getattr(request.app.state, "agent_manager", None)
    if manager is None:
        raise ApiHTTPException(
            status_code=503,
            code="agent_manager_unavailable",
            message="No fleet agent manager holds delegated obligations on this host.",
        )
    return manager


def _obligations_unavailable(error: DelegatedObligationStoreError) -> ApiHTTPException:
    return ApiHTTPException(
        status_code=503,
        code="delegated_obligations_unavailable",
        message=f"The delegated refund obligations cannot be read: {error}",
    )


@router.post("/delegated-obligations/resolve")
async def resolve_delegated_obligation(
    request: Request, response: Response, body: ResolveObligationBody,
):
    """Drop one delegated refund obligation an operator reconciled.

    For a hold core never retries, and for a record left with no amount.
    Use it only once the creditor wallet's own record of the allocation has
    been reconciled. 404 when no such obligation is recorded.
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
