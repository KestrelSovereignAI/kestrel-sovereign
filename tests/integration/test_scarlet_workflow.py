"""Exercise Scarlet render correlation on the installed Workflows run plane."""

from datetime import UTC, datetime, timedelta

import pytest

from demos.scarlet_video import RenderTicket, ScarletVideoError
from demos.scarlet_workflow import export_stage, recover_render, remember_render, start_or_recover_render
from kestrel_sdk.operator import (
    RUN_LAUNCH_ACTION,
    RUN_READ_ACTION,
    OperatorContext,
    RunAttempt,
    RunConflictError,
    RunLaunch,
    RunNotFoundError,
    RunSource,
    RunState,
)
from kestrel_sdk.operator.targets import ExecutionTargetReference
from kestrel_sovereign.storage.db import SQLiteBackend

WorkflowsRunService = pytest.importorskip(
    "kestrel_feature_workflows.operator_runs"
).WorkflowsRunService


def _operator(tenant: str) -> OperatorContext:
    now = datetime.now(UTC)
    return OperatorContext(
        principal_id="demo-editor",
        tenant_id=tenant,
        granted_actions=frozenset({RUN_LAUNCH_ACTION, RUN_READ_ACTION}),
        granted_capabilities=frozenset({"video.export"}),
        permitted_boundary_ids=frozenset({"review-copies"}),
        correlation_id=f"export-{tenant}",
        issued_at=now - timedelta(minutes=1),
        expires_at=now + timedelta(minutes=10),
    )


async def test_scarlet_render_is_recoverable_in_original_workflow_attempt(tmp_path):
    path = str(tmp_path / "workflows.db")
    context = _operator("kestrel-demo")
    backend = SQLiteBackend(path)
    await backend.connect()
    ticket = RenderTicket("prj_story", "version_saved", "rnd_first")
    stage = export_stage("story-production", ticket.project_id, ticket.version_id)
    attempt = RunAttempt(stage.run_id, stage.stage_id, "attempt-1", 1)
    try:
        service = WorkflowsRunService(backend)
        await service.initialize()
        await service.launch_run(RunLaunch(
            run_id=attempt.run_id, kind="video.export", source=RunSource.MANUAL,
            initiated_by=context.principal_id, tenant_id=context.tenant_id,
            target=ExecutionTargetReference("story", "review-copies", "video.export"),
            idempotency_key="story-production-export",
        ), context)
        lifecycle = service.lifecycle
        lease = await lifecycle.claim_accepted("video-worker", accepted_kinds={"video.export"})
        assert lease is not None
        await lifecycle.transition_run(lease, RunState.RUNNING)
        await lifecycle.project_stage(lease, stage)
        await lifecycle.create_attempt(lease, attempt)
        await lifecycle.transition_stage(lease, attempt.stage_id, RunState.RUNNING)
        with pytest.raises(ScarletVideoError, match="Reconcile"):
            await start_or_recover_render(service, lease, context, None,
                                          project_id=ticket.project_id, version_id=ticket.version_id)
        first = await remember_render(lifecycle, lease, attempt, ticket)
        assert await remember_render(lifecycle, lease, attempt, ticket) == first
        with pytest.raises(RunConflictError):
            await remember_render(lifecycle, lease, attempt, RenderTicket(
                ticket.project_id, ticket.version_id, "rnd_different",
            ))
    finally:
        await backend.close()

    restarted_backend = SQLiteBackend(path)
    await restarted_backend.connect()
    try:
        restarted = WorkflowsRunService(restarted_backend)
        await restarted.initialize()
        jobs = await restarted.list_external_jobs(attempt.run_id, context)
        assert jobs == (first,)
        assert await start_or_recover_render(restarted, lease, context, None,
                                             project_id=ticket.project_id, version_id=ticket.version_id) == ticket
        with pytest.raises(RunConflictError, match="stage does not exist"):
            await start_or_recover_render(restarted, lease, context, None,
                                          project_id=ticket.project_id, version_id="other_revision")
        with pytest.raises(ScarletVideoError, match="Reconcile"):
            recover_render(RunAttempt(attempt.run_id, attempt.stage_id, "attempt-2", 2),
                           jobs, project_id=ticket.project_id, version_id=ticket.version_id)
        with pytest.raises(RunNotFoundError):
            await restarted.list_external_jobs(attempt.run_id, _operator("another-tenant"))
    finally:
        await restarted_backend.close()
