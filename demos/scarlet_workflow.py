"""Bind an acknowledged Scarlet render to an existing Workflows attempt."""

import json
from collections.abc import Iterable
from hashlib import sha256
from typing import Protocol
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from kestrel_sdk.operator import ExternalEngineJobLink, RunAttempt, RunStage, RunState

from .scarlet_video import (
    RenderTicket,
    ScarletVideo,
    ScarletVideoError,
    validate_revision,
)

SCARLET_ENGINE = "scarlet"
SCARLET_EXPORT = "video.export"


class ExportJobRecorder(Protocol):
    async def attach_external_job(self, lease, link: ExternalEngineJobLink) -> ExternalEngineJobLink: ...


def _identity(attempt: RunAttempt) -> tuple[str, str, str, str]:
    return attempt.run_id, attempt.stage_id, attempt.attempt_id, SCARLET_ENGINE


def export_owner(attempt: RunAttempt) -> UUID:
    """Reconstruct the same Scarlet retention claim from durable Workflows identity."""
    return uuid5(NAMESPACE_URL, json.dumps(_identity(attempt), separators=(",", ":")))


async def remember_render(
    lifecycle: ExportJobRecorder, lease, attempt: RunAttempt, ticket: RenderTicket
) -> ExternalEngineJobLink:
    """Record a confirmed response with the current Workflows producer lease."""
    if ticket.owner != str(export_owner(attempt)):
        raise ScarletVideoError("The returned owner does not belong to this workflow attempt.")
    link = ExternalEngineJobLink(*_identity(attempt), ticket.render_id)
    saved = await lifecycle.attach_external_job(lease, link)
    if saved != link:
        raise ScarletVideoError("Workflows did not acknowledge the original Scarlet render.")
    return saved


def recover_render(
    attempt: RunAttempt,
    jobs: Iterable[ExternalEngineJobLink],
    *,
    project_id: str,
    version_id: str,
) -> RenderTicket:
    """Use a known job for the admitted attempt and its pinned editor inputs.

    The caller reads the authorized Workflows links before invoking this
    function. Missing evidence requires reconciliation rather than a POST.
    """
    matches = [
        link for link in jobs
        if (link.run_id, link.stage_id, link.attempt_id, link.engine) == _identity(attempt)
    ]
    if len(matches) != 1:
        raise ScarletVideoError("The Scarlet render for this attempt could not be confirmed. Reconcile the attempt before retrying.")
    return RenderTicket(project_id, version_id, matches[0].external_job_id, str(export_owner(attempt)))


def export_stage(run_id: str, project_id: str, version_id: str) -> RunStage:
    """Project an export stage for an exact Scarlet project and saved version."""
    validate_revision(project_id, version_id)
    selection = sha256(f"{project_id}\0{version_id}".encode()).hexdigest()
    return RunStage(run_id, f"scarlet-export-{selection}", SCARLET_EXPORT)


async def start_or_recover_render(
    runs, lease, context, video: ScarletVideo, *, project_id: str, version_id: str
) -> RenderTicket:
    """Dispatch only the first claimed attempt, or recover its confirmed render."""
    context.require_tenant(lease.tenant_id)
    stage = export_stage(lease.run_id, project_id, version_id)
    lifecycle = runs.lifecycle
    attempts = await lifecycle.list_attempts(lease, stage.stage_id, limit=2)
    if len(attempts) > 1:
        raise ScarletVideoError("Multiple Scarlet attempts require reconciliation.")
    if attempts:
        jobs = await runs.list_external_jobs(lease.run_id, context)
        return recover_render(attempts[0], jobs, project_id=project_id, version_id=version_id)

    await lifecycle.transition_stage(lease, stage.stage_id, RunState.RUNNING)
    # Workflows grants attempt 1 once. Competing callers propose different IDs,
    # so only the winner can dispatch even when they share the same lease.
    attempt = RunAttempt(lease.run_id, stage.stage_id, uuid4().hex, 1)
    await lifecycle.create_attempt(lease, attempt)
    ticket = await video.request_export(project_id, version_id, owner=export_owner(attempt))
    await remember_render(lifecycle, lease, attempt, ticket)
    return ticket
