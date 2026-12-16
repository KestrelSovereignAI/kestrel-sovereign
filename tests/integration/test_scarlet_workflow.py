"""Exercise Scarlet render correlation on the installed Workflows run plane."""

import asyncio
import hashlib
import json
import os
import re
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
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

from demos.scarlet_edit import Trim, choose_revision, propose_scene
from demos.scarlet_video import RenderTicket, ScarletVideo, ScarletVideoError
from demos.scarlet_workflow import (
    export_owner,
    export_stage,
    recover_render,
    remember_render,
    start_or_recover_render,
)
from kestrel_sovereign.storage.db import SQLiteBackend

if not os.environ.get("SCARLET_ENGINE"):
    pytest.importorskip("kestrel_feature_workflows.operator_runs")
from kestrel_feature_workflows.operator_runs import (
    RunLeaseLostError,
    WorkflowsRunService,
)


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


async def _launch_export(service, context, stage):
    await service.initialize()
    await service.launch_run(RunLaunch(
        run_id=stage.run_id, kind="video.export", source=RunSource.MANUAL,
        initiated_by=context.principal_id, tenant_id=context.tenant_id,
        target=ExecutionTargetReference("story", "review-copies", "video.export"),
        idempotency_key="story-production-export",
    ), context)
    lifecycle = service.lifecycle
    lease = await lifecycle.claim_accepted("video-worker", accepted_kinds={"video.export"})
    assert lease is not None
    await lifecycle.transition_run(lease, RunState.RUNNING)
    await lifecycle.project_stage(lease, stage)
    return lease


async def test_scarlet_render_is_recoverable_in_original_workflow_attempt(tmp_path):
    path = str(tmp_path / "workflows.db")
    context = _operator("kestrel-demo")
    backend = SQLiteBackend(path)
    await backend.connect()
    stage = export_stage("story-production", "prj_story", "version_saved")
    attempt = RunAttempt(stage.run_id, stage.stage_id, "attempt-1", 1)
    ticket = RenderTicket("prj_story", "version_saved", "rnd_first", str(export_owner(attempt)))
    try:
        service = WorkflowsRunService(backend)
        lease = await _launch_export(service, context, stage)
        lifecycle = service.lifecycle
        for project, version in (("prj_story", "head"), ("../other", "saved")):
            with pytest.raises(ScarletVideoError):
                await start_or_recover_render(service, lease, context, None,
                                              project_id=project, version_id=version)
        assert not await lifecycle.list_attempts(lease, stage.stage_id)
        await lifecycle.create_attempt(lease, attempt)
        await lifecycle.transition_stage(lease, attempt.stage_id, RunState.RUNNING)
        with pytest.raises(ScarletVideoError, match="Reconcile"):
            await start_or_recover_render(service, lease, context, None,
                                          project_id=ticket.project_id, version_id=ticket.version_id)
        with pytest.raises(ScarletVideoError, match="owner"):
            await remember_render(lifecycle, lease, attempt, RenderTicket("prj_story", "version_saved", "rnd_first"))
        first = await remember_render(lifecycle, lease, attempt, ticket)
        assert await remember_render(lifecycle, lease, attempt, ticket) == first
        with pytest.raises(RunConflictError):
            await remember_render(lifecycle, lease, attempt, RenderTicket(
                ticket.project_id, ticket.version_id, "rnd_different", ticket.owner,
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


@asynccontextmanager
async def _isolated_engine(engine: Path, home: Path):
    """Port zero and a new data root keep personal editor projects out of scope."""
    log = home / ("restart.log" if (home / "engine.log").exists() else "engine.log")
    with log.open("xb") as output:
        process = await asyncio.create_subprocess_exec(
            str(engine), "serve", "--port", "0", "--data", str(home / "editor"),
            cwd=home, stdout=output, stderr=output,
            env={**os.environ, "SCARLET_TELEMETRY_ENABLED": "false"},
        )
        try:
            async with asyncio.timeout(20):
                while process.returncode is None:
                    listening = re.search(r"Scarlet engine listening on 127\.0\.0\.1:(\d+)", log.read_text())
                    if listening:
                        break
                    await asyncio.sleep(0.1)
                else:
                    raise RuntimeError("Scarlet exited before reporting its loopback port")
            yield f"http://127.0.0.1:{listening[1]}"
        finally:
            if process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 8)
                except TimeoutError:
                    process.kill()
                    await process.wait()


async def _propose_trim(home, engine, origin, token_file, project, media, monkeypatch):
    from kestrel_feature_mcp.feature import MCPAgent
    from kestrel_feature_mcp.local import LOCAL_PROFILES_FILE
    from kestrel_sdk.tools.result import ToolResultStatus

    from kestrel_sovereign.kestrel_agent import KestrelAgent
    from kestrel_sovereign.llm.service import LLMService

    did = "did:test:scarlet-editor"
    tools = ["project_get", "timeline_get", "timeline_propose"]
    profile = home / "profiles.json"
    profile.write_text(json.dumps({did: {"scarlet": {
        "command": str(engine), "cwd": str(home), "tools": tools,
        "args": ["mcp", "--server", origin, "--token-file", str(token_file), "--project", project],
    }}}))
    monkeypatch.setenv(LOCAL_PROFILES_FILE, str(profile))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    async with AsyncExitStack() as cleanup:
        model = LLMService(agent_data_dir=home)
        cleanup.push_async_callback(model.close)
        agent = KestrelAgent(did=did, storage_path=str(home / "agent.db"),
                             allowed_features=set(), sync_enabled=False, llm_service=model)
        feature = MCPAgent(agent)
        await agent._register_feature(feature)
        cleanup.push_async_callback(agent._unregister_feature_runtime, feature, unload=True)
        mounted = await feature.load_tool("local:scarlet")
        assert mounted.status is ToolResultStatus.OK, mounted.error
        owner = feature._local_connections["scarlet"].owner
        handles = {name.rsplit("__", 1)[-1]: agent._direct_tools[name]
                   for name, source in agent._tool_to_feature.items() if source == owner}
        assert set(handles) == set(tools)

        async def call(name, **kwargs):
            result = await handles[name].execute(**kwargs)
            assert result["status"] == "ok", name
            return result["confirmation"]

        source = {"project": project, "media": media, "clip": "recorded-action"}
        before = await propose_scene(
            call, **source, trim=Trim(4, 7), request="Show the recorded action",
            reason="Keep the click and its result together",
        )
        with pytest.raises(ScarletVideoError, match="does not cover"):
            await propose_scene(call, **source, trim=Trim(3, 10000), previous=before,
                                request="Hold much longer", reason="Test the source boundary")
        after = await propose_scene(
            call, **source, trim=Trim(3, 7), previous=before,
            request="Give me one more second to read before the click",
            reason="Start a second earlier without losing the recorded result",
        )
        return before, after


@pytest.mark.skipif(not os.environ.get("SCARLET_ENGINE"), reason="Requires a local Scarlet engine and a real clip")
async def test_live_scarlet_mounted_edit_and_recovered_export(tmp_path, monkeypatch):
    """Exercise an actual pinned MCP edit and the first-dispatch path on one isolated run."""
    engine = Path(os.environ["SCARLET_ENGINE"]).resolve(strict=True)
    clip = Path(os.environ["SCARLET_TEST_CLIP"]).resolve(strict=True)
    source_digest = os.environ["SCARLET_TEST_CLIP_SHA256"]
    tmp_path.chmod(0o700)
    context = _operator("kestrel-demo")
    path = str(tmp_path / "workflows.db")
    async with _isolated_engine(engine, tmp_path) as origin:
        token = tmp_path / "editor" / "access-token"
        async with ScarletVideo.connect(origin, token.read_text().strip()) as editor:
            project = await editor.create_project("Recorded action", width=1920, height=1080, fps=30)
            with pytest.raises(ScarletVideoError, match="differs"):
                await editor.import_clip(project, clip, expected_sha256=hashlib.sha256(b"other take").hexdigest())
            media = await editor.import_clip(project, clip, expected_sha256=source_digest)
            source = {"project": project, "media": media, "sha256": source_digest}
            (tmp_path / "source.json").write_text(json.dumps(source, indent=2) + "\n")
            before, after = await _propose_trim(tmp_path, engine, origin, token, project, media, monkeypatch)
            version = after.version
            stage = export_stage("recording", project, version)
            backend = SQLiteBackend(path)
            await backend.connect()
            try:
                service = WorkflowsRunService(backend)
                lease = await _launch_export(service, context, stage)
                ticket = await start_or_recover_render(service, lease, context, editor,
                                                        project_id=project, version_id=version)
                # Expire a real claim after acknowledgement, independently of render time.
                lease = await service.lifecycle.renew_lease(lease, lease_seconds=0.1)
            finally:
                await backend.close()

    async with (
        _isolated_engine(engine, tmp_path) as origin,
        ScarletVideo.connect(origin, token.read_text().strip()) as editor,
    ):
        # An existing attempt must be readable after reopening, without an editor to dispatch to.
        reopened = SQLiteBackend(path)
        await reopened.connect()
        try:
            service = WorkflowsRunService(reopened)
            await service.initialize()
            # Use Workflows' normal claim path, never an expired producer token.
            async with asyncio.timeout(10):
                while (successor := await service.lifecycle.claim_accepted(
                    "replacement-worker", accepted_kinds={stage.kind}
                )) is None:
                    await asyncio.sleep(0.05)
            assert successor.run_id == lease.run_id and successor.fence > lease.fence
            with pytest.raises(RunLeaseLostError):
                await start_or_recover_render(service, lease, context, None,
                                              project_id=project, version_id=version)
            recovered = await start_or_recover_render(service, successor, context, None,
                                                       project_id=project, version_id=version)
            assert recovered == ticket
            jobs = await service.list_external_jobs(stage.run_id, context)
            assert [job.external_job_id for job in jobs] == [ticket.render_id]
        finally:
            await reopened.close()
        assets = (await editor._client.get("/api/exports")).json()["renders"]
        assert [item["id"] for item in assets] == [ticket.render_id], "Export was not retained across restart"
        output = tmp_path / "scene.mp4"
        result = await editor.download_export(recovered, output, timeout=60)
        assert result.bytes_written == output.stat().st_size > 0
        assert result.sha256 == hashlib.sha256(output.read_bytes()).hexdigest()
        probe = await asyncio.create_subprocess_exec(
            "ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(output),
            stdout=asyncio.subprocess.PIPE,
        )
        duration, _ = await probe.communicate()
        assert probe.returncode == 0
        assert float(duration) == pytest.approx(4, abs=1/30)
        assert choose_revision(before, after, result, output, accept=False) == before
        assert choose_revision(before, after, result, output, accept=True) == after
        with pytest.raises(ScarletVideoError, match="different scene revision"):
            choose_revision(before, after, replace(result, ticket=replace(ticket, version_id=before.version)),
                            output, accept=True)
        with pytest.raises(ScarletVideoError, match="distinct versions"):
            choose_revision(replace(before, version="other"), after, result, output, accept=False)
        with pytest.raises(ScarletVideoError, match="changed after export"):
            choose_revision(before, after, result, clip, accept=True)
        (tmp_path / "revisions.json").write_text(json.dumps([asdict(before), asdict(after)], indent=2))
        (tmp_path / "export.json").write_text(json.dumps(asdict(result), indent=2) + "\n")
        with pytest.raises(ScarletVideoError, match="no export owner"):
            await editor.release_export(replace(recovered, owner=None))
        with pytest.raises(ScarletVideoError, match="export owner"):
            await editor.release_export(replace(recovered, owner=str(uuid4())))
        assert (await editor._client.get("/api/exports")).json()["renders"][0]["id"] == ticket.render_id
        await editor.release_export(recovered)
        assert (await editor._client.get("/api/exports")).json()["renders"] == []
