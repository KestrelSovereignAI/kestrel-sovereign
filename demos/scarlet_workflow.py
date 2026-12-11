"""Bind an acknowledged Scarlet render to an existing Workflows attempt."""

from collections.abc import Iterable
from typing import Protocol

from kestrel_sdk.operator import ExternalEngineJobLink, RunAttempt

from .scarlet_video import RenderTicket, ScarletVideoError


SCARLET_ENGINE = "scarlet"


class ExportJobRecorder(Protocol):
    async def attach_external_job(self, lease, link: ExternalEngineJobLink) -> ExternalEngineJobLink: ...


def _identity(attempt: RunAttempt) -> tuple[str, str, str, str]:
    return attempt.run_id, attempt.stage_id, attempt.attempt_id, SCARLET_ENGINE


async def remember_render(
    lifecycle: ExportJobRecorder, lease, attempt: RunAttempt, ticket: RenderTicket
) -> ExternalEngineJobLink:
    """Record a confirmed response with the current Workflows producer lease."""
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
    return RenderTicket(project_id, version_id, matches[0].external_job_id)
