"""The visual product run shared by the local and remote inference fixtures.

One keyed host drives a real Docker browser built for this run. A model reads
a code that only the screen shows and proposes one observation-bound action
that types it. The document is published as a durable artifact that survives
the browser's release. The fixtures differ only in where inference runs,
which :class:`InferenceUnderTest` describes. The local fixture stays
local-only: it is the witness that local-only refuses remote models.

Run it only against an isolated, disposable Docker daemon that no other client
changes from the first build snapshot through cleanup. See
``scripts/visual_build_custody.py``.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import socket
from typing import Any, Awaitable, Callable, Optional
from uuid import uuid4

import httpx
from cryptography.fernet import Fernet

from scripts.visual_build_custody import (
    BuildWindow,
    build_arguments,
    image_store,
    retire_keeping_primary_failure,
)

#: What the model is asked to do. The task contains no code: only actual
#: screen pixels reveal it.
PLAN_PROMPT = ("Read the displayed screen code. Append exactly one space followed by that code at the current text caret, "
    'using a single action of kind "type", with the code in its "text" field. '
    'Do not scroll, click or replace existing text.')


@dataclass(frozen=True)
class InferenceUnderTest:
    """Where the run's visual inference happens, and what it must prove there.

    ``llm_config`` is the host's whole ``[llm]`` section: the one route under
    test and nothing to fall back to. ``configure_agent`` runs once the agent
    is initialized. ``before_plan`` runs just before the planning request,
    with ``(agent, client, plan_url, payload)``. ``after_plan`` runs once the
    proposal is checked, with the custody record to extend.
    """

    visual_model: str
    llm_config: dict
    visual_request_options: Optional[dict] = None
    configure_agent: Optional[Callable[[Any], None]] = None
    before_plan: Optional[Callable[[Any, httpx.AsyncClient, str, dict], Awaitable[None]]] = None
    after_plan: Optional[Callable[[dict], None]] = None


def isolate_environment(tmp_path: Path, monkeypatch) -> str:
    """Give this process the smoke instance's environment; return its API key.

    Nothing that configures another Kestrel install, and no credential-shaped
    variable, crosses over.
    """
    for name in tuple(os.environ):
        if name.startswith(("KESTREL_","OTEL_")) or name.endswith(("_API_KEY","_TOKEN","_SECRET")):
            monkeypatch.delenv(name,raising=False)
    from kestrel_sovereign.cli_demo import _build_smoke_env
    (tmp_path/"home").mkdir();(tmp_path/"data").mkdir()
    for name,value in _build_smoke_env(os.environ,home=tmp_path/"home",data_dir=tmp_path/"data",
                                      data_key=Fernet.generate_key().decode()).items():
        monkeypatch.setenv(name,value)
    key="visual-product-"+secrets.token_hex(24)
    monkeypatch.setenv("KESTREL_API_KEY",key)
    monkeypatch.setenv("KESTREL_DATA_KEY",Fernet.generate_key().decode())
    monkeypatch.setenv("KESTREL_TRACING_ENABLED","0")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED","1")
    monkeypatch.setenv("KESTREL_SKIP_DOTENV","1")
    return key


async def run_visual_product(tmp_path: Path, monkeypatch, *, inference: InferenceUnderTest, key: str,
                             docker_socket: str, output: Path, identity: str, custody: dict,
                             record: Callable[[], None]) -> None:
    """Build, serve, plan, act, publish and retire; custody is written ahead."""
    from kestrel_sovereign.visual_computer.docker import DockerBoundary,LABEL,PROVIDER
    from scripts.verify_visual_browser_sandbox import CONTEXT,source_identity
    boundary=DockerBoundary(docker_socket)
    tag="kestrel-visual-host-proof:"+identity
    custody["source_before"]=source_identity()
    # Write ahead: the tag and label that find this run's image even when the
    # build never returns its ID.
    custody.update(image_tag=tag,image_label=f"{LABEL}.proof={identity}",build="not started");record()
    agent=llm=runner=serving=None
    app=lifespan=None
    sock=None
    window=None
    try:
        custody["image_store"]=await image_store(boundary);record()
        window=await BuildWindow.open(boundary)
        # Write ahead what existed before the build, so that a hard kill (whose
        # cleanup never runs) still leaves what tells the build's images apart.
        (output/"images-before-build.private.txt").write_text("".join(i+"\n" for i in sorted(window.before)))
        custody.update(build="started",build_started_at=datetime.now(UTC).isoformat());record()
        build=await boundary.invoke(build_arguments(LABEL,identity,tag,CONTEXT),timeout=600)
        await window.close(boundary)
        custody["build"]="completed";record()
        (output/"build.log").write_bytes(build)
        image=json.loads(await boundary.invoke(["image","inspect",tag]))[0]
        assert image["Config"]["Labels"][LABEL+".proof"]==identity
        custody["image_id"]=image["Id"];record()
        from kestrel_sovereign import server
        from kestrel_sovereign.kestrel_agent import KestrelAgent
        from kestrel_sovereign.llm import service as llm_module
        from kestrel_sovereign.features.visual_computer import feature as visual_feature
        from kestrel_sovereign.visual_computer.runtime import VisualAction
        config={"enabled":True,"granted_actions":[a.value for a in VisualAction],"operation_seconds":120,
            "visual_model":inference.visual_model,
            "providers":{PROVIDER:{"docker_socket":docker_socket,"image":"local-worker@"+image["Id"],"profile_id":"offline-v1"}},
            "drivers":{PROVIDER:{"docker_socket":docker_socket}}}
        if inference.visual_request_options is not None:
            config["visual_request_options"]=inference.visual_request_options
        monkeypatch.setattr(visual_feature,"load_section",lambda section:{"visual_computer":config})
        # Configure the production registry, including its retained catalog,
        # with the one route under test. No model operation is replaced.
        load_section=llm_module.load_section
        monkeypatch.setattr(llm_module,"load_section",
                            lambda section:inference.llm_config if section=="llm" else load_section(section))
        llm=llm_module.LLMService(agent_data_dir=tmp_path)
        await llm.discover_all_models(use_cache=False)
        agent=KestrelAgent(did="did:test:visual-host-product",storage_path=str(tmp_path/"agent.db"),
            llm_service=llm,allowed_features={"VisualComputerFeature","ArtifactsFeature"})
        app=server.app;lifespan=app.router.lifespan_context
        monkeypatch.setattr(app.state,"agent",agent,raising=False)
        monkeypatch.setattr(app.state,"agent_manager",None,raising=False)
        await agent.initialize()
        if inference.configure_agent is not None:
            inference.configure_agent(agent)
        assert {"visual_plan","visual_computer_action","artifact_publish_text"} <= {
            item["function"]["name"] for item in agent._build_all_tools()}
        server._mount_feature_routers(app)
        import uvicorn
        sock=socket.socket();sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
        runner=uvicorn.Server(uvicorn.Config(app,log_config=None,access_log=False,lifespan="off"))
        serving=asyncio.create_task(runner.serve(sockets=[sock]))
        async with asyncio.timeout(15):
            while not runner.started:await asyncio.sleep(.01)
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",trust_env=False,
                                     headers={"X-API-Key":key},timeout=130) as client:
            base="/api/visual-computer"
            now=datetime.now(UTC)
            value={"request_id":identity,"provider_id":PROVIDER,"profile_id":"offline-v1",
                "image":"local-worker@"+image["Id"],"surface":"browser","location":"local",
                "required_capabilities":["screenshot","click","type","key","takeover","files"],
                "requested_at":now.isoformat(),"expires_at":(now+timedelta(minutes=10)).isoformat(),
                "idle_ttl_seconds":300,"ready_timeout_seconds":30,"max_hourly_cost_usd":"0","max_total_cost_usd":"0"}
            response=await client.post(base+"/requests",json=value)
            assert response.status_code==200,response.text
            session=response.json();sid=session["session_id"];custody["session_id"]=sid;record()
            async def act(action):
                response=await client.get(base+f"/sessions/{sid}/observation");assert response.status_code==200,response.text
                frame=response.json()["frame"]
                request={"action_id":uuid4().hex,"session_id":sid,"observation_id":frame["observation_id"],
                    "control_epoch":session["control_epoch"],"not_after":(datetime.now(UTC)+timedelta(seconds=15)).isoformat(),"action":action}
                response=await client.post(base+f"/sessions/{sid}/actions",json=request)
                assert response.status_code==200,response.text
                return response.json()
            await act({"kind":"click","x":20,"y":20})
            code="HARBOR-"+secrets.token_hex(3).upper()
            await act({"kind":"type","text":"Screen code: "+code})
            plan_url=base+f"/sessions/{sid}/plan"
            payload={"prompt":PLAN_PROMPT}
            if inference.before_plan is not None:
                await inference.before_plan(agent,client,plan_url,payload)
            response=await client.post(plan_url,json=payload)
            assert response.status_code==200,response.text
            proposed=response.json();request=proposed["action_request"]
            (output/"proposal.json").write_text(json.dumps(proposed,indent=2)+"\n")
            assert request is not None and request["action"]["kind"]=="type",proposed
            assert request["action"]["text"].strip()==code,proposed
            if inference.after_plan is not None:
                inference.after_plan(custody);record()
            response=await client.post(base+f"/sessions/{sid}/actions",json=request)
            assert response.status_code==200,response.text
            receipt=response.json()
            assert (await client.post(base+f"/sessions/{sid}/actions",json=request)).json()==receipt
            pause={"request_id":uuid4().hex,"session_id":sid,"expected_control_epoch":0,"operation":"pause"}
            response=await client.post(base+f"/sessions/{sid}/stop",json=pause);assert response.status_code==200,response.text
            # The registered broker owns the original workspace operation and
            # both visual/artifact policies through native export and commit.
            current=await client.get(base+f"/sessions/{sid}")
            assert current.status_code==200,current.text
            paused=current.json()["session"]
            export={"transfer_id":uuid4().hex,"session_id":sid,"lease_id":paused["lease_id"],
                "control_epoch":paused["control_epoch"],"workspace_id":"browser","expires_at":paused["expires_at"],
                "limits":{"max_files":1,"max_file_bytes":128*1024,"max_total_bytes":128*1024},
                "paths":["document.html"],"entrypoint":"document.html"}
            published=await client.post("/api/artifacts/workspaces/publish",json={"request":export,
                "publication_key":identity,"title":"Visual product document"})
            assert published.status_code==200,published.text
            ref=published.json()["receipt"]["ref"]
            saved=await client.get(f'/api/artifacts/{ref["artifact_id"]}/revisions/{ref["revision_id"]}/file',params={"path":"document.html"})
            assert saved.status_code==200,saved.text
            document=saved.content
            assert document.count(code.encode())==2
            (output/"document.html").write_bytes(document)
            custody.update(cognitive_task=True,document_sha256=sha256(document).hexdigest(),
                action_id=receipt["action_id"],observation_id=request["observation_id"],control_epoch=request["control_epoch"],artifact_ref=ref)
            response=await client.post(base+f"/sessions/{sid}/release")
            assert response.status_code==200,response.text
            reopened=await client.get(f'/api/artifacts/{ref["artifact_id"]}/revisions/{ref["revision_id"]}/file',params={"path":"document.html"})
            assert reopened.status_code==200 and reopened.content==document
            custody["artifact_survives_browser_release"]=True
            record()
        custody["source_unchanged"]=source_identity()==custody["source_before"]
        assert custody["source_unchanged"]
    except BaseException as error:
        # Name the primary failure before cleanup, whose own assertion would
        # otherwise be the one reported. Re-raised unchanged.
        custody["primary_failure"]={"type":type(error).__qualname__,"reason":str(error)[:300]};record()
        raise
    finally:
        async def stop_host():
            if runner is not None and serving is not None and not serving.done() and custody["session_id"]:
                try:
                    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",trust_env=False,
                                                 headers={"X-API-Key":key},timeout=30) as cleanup:
                        response=await cleanup.post(f'/api/visual-computer/sessions/{custody["session_id"]}/release')
                        custody["final_host_release_status"]=response.status_code
                except Exception as error:
                    custody["final_host_release_error"]=type(error).__name__
            if runner is not None:runner.should_exit=True
            if serving is not None:await asyncio.wait_for(serving,15)
            if sock is not None:sock.close()
            if app is not None:
                server._unmount_feature_routers(app);app.router.lifespan_context=lifespan
            if agent is not None:
                from kestrel_sovereign.testing.native_shutdown_budget import shutdown_fixture_agent
                await shutdown_fixture_agent(agent)
            if llm is not None:await llm.close()

        await finish_run(boundary,stop_host=stop_host,custody=custody,record=record,
                         label=LABEL,identity=identity,tag=tag,window=window)


async def finish_run(boundary, *, stop_host: Callable[[], Awaitable[None]], custody: dict,
                     record: Callable[[], None], **retire_arguments) -> None:
    """Stop the host, then retire the run's Docker resources, without replacing a failure in flight.

    A failure is in flight when the run's body recorded one, or when stopping
    the host raised. While one is, an ordinary error from either step is
    recorded in custody instead of raised. An interrupt or a cancellation
    while the host stops is always raised: it must still stop the session.
    The cleanup assertions run only when nothing failed: custody carries the
    cleanup result either way. Forced test cleanup cannot prove host cleanup.
    """
    custody["physical_cleanup_confirmed"]=False
    custody["forced_cleanup_containers"]=[]
    try:
        try:
            await stop_host()
        except BaseException as error:
            failure={"type":type(error).__qualname__,"reason":str(error)[:300],"during":"host shutdown"}
            if "primary_failure" not in custody:
                custody["primary_failure"]=failure
                raise
            custody["host_shutdown_failure"]=failure
            # The run's own failure is propagating: an ordinary error here
            # would replace it. An interrupt still goes up.
            if not isinstance(error, Exception):
                raise
        finally:
            # Retire only this fixture, even after another cleanup failure,
            # and found by its label even when the build never returned.
            # Custody names each removal's target before it is removed.
            retired=await retire_keeping_primary_failure(boundary,primary_failed="primary_failure" in custody,
                                                         custody=custody,before_removal=lambda resource:record(),
                                                         force_containers=True,
                                                         **retire_arguments)
        custody["physical_cleanup_confirmed"]=bool(retired) and not custody["forced_cleanup_containers"]
        if "primary_failure" not in custody:
            assert not custody["forced_cleanup_containers"], "host left fixture containers requiring forced cleanup"
            assert retired, "fixture cleanup unconfirmed; see custody.json"
    finally:
        record()
