"""Actual shipped console and real initialized host; no substituted auth/router."""

import asyncio
import base64
import json
from io import BytesIO
import os
from pathlib import Path
import shutil
import socket

import pytest

from kestrel_sovereign.testing.native_shutdown_budget import shutdown_fixture_agent


def test_disposable_host_clears_preloaded_sign_in_providers(monkeypatch, prepare_disposable_host):
    from fastapi import FastAPI

    monkeypatch.setenv('OIDC_PROVIDERS', 'unconfigured')
    monkeypatch.setenv('KESTREL_SERVE_UI', 'false')
    prepare_disposable_host()
    from kestrel_sovereign import server
    from kestrel_sovereign.endpoints.auth_oauth import get_sign_in_providers, register_oauth

    assert server.SERVE_UI
    monkeypatch.setenv('OIDC_PROVIDERS', 'fixture')
    monkeypatch.setenv('OIDC_FIXTURE_METADATA_URL', 'https://issuer.example.test/.well-known/openid-configuration')
    monkeypatch.setenv('OIDC_FIXTURE_CLIENT_ID', 'fixture-client')
    monkeypatch.setenv('OIDC_FIXTURE_CLIENT_SECRET', 'fixture-secret')
    monkeypatch.setenv('OIDC_FIXTURE_SUBJECT_EMAILS', '{"operator-id":"operator@example.test"}')
    configured_app = FastAPI()
    register_oauth(configured_app)
    providers = get_sign_in_providers(configured_app)
    assert 'fixture' in providers
    monkeypatch.setattr(server.app.state, 'sign_in_providers', providers)

    prepare_disposable_host()

    assert not any(name.startswith('OIDC_') for name in os.environ)
    assert not get_sign_in_providers(server.app)


@pytest.mark.asyncio
async def test_production_console_artifact_upload_edit_recovery_discovery_and_conflict(
    tmp_path, monkeypatch, prepare_disposable_host
):
    project_root = Path(__file__).resolve().parents[2]
    if not shutil.which('node') or not (project_root / 'node_modules/playwright/package.json').exists():
        pytest.skip('Browser evidence requires the project Node/Playwright runtime')
    prepare_disposable_host()
    from kestrel_sovereign import server
    from kestrel_sovereign.kestrel_agent import KestrelAgent
    from kestrel_sovereign.llm.service import LLMService
    from kestrel_sdk.payer_policy import PayerKind, PayerPolicy, PayerSpec
    import uvicorn

    key = 'artifact-browser-disposable-test-key'
    monkeypatch.setenv('KESTREL_API_KEY', key)
    if os.environ.get('ARTIFACT_TEST_RENDERER_IMAGE'):
        monkeypatch.setenv('KESTREL_ARTIFACT_RENDERER_IMAGE', os.environ['ARTIFACT_TEST_RENDERER_IMAGE'])
    llm = LLMService()
    host_policy = PayerPolicy.host_env_default()
    policy = PayerPolicy(**{field: PayerSpec(vendor=getattr(host_policy, field).vendor, kind=PayerKind.NONE)
                            for field in ('llm', 'storage', 'compute', 'tools', 'comms')})
    agent = KestrelAgent(did='did:test:artifact-browser', storage_path=str(tmp_path / 'agent.db'),
                         llm_service=llm, payer_policy=policy, allowed_features={'ArtifactsFeature'})
    app = server.app
    lifespan = app.router.lifespan_context
    monkeypatch.setattr(app.state, 'agent', agent, raising=False)
    monkeypatch.setattr(app.state, 'agent_manager', None, raising=False)
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    serving = None
    runner = None
    try:
        await agent.initialize()
        assert {'artifact_publish_text', 'artifact_get', 'artifact_list', 'artifact_publication_status'} <= {
            item['function']['name'] for item in agent._build_all_tools()}
        server._mount_feature_routers(app)
        runner = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False, lifespan='off'))
        serving = asyncio.create_task(runner.serve(sockets=[sock]))
        async with asyncio.timeout(15):
            while not runner.started:
                await asyncio.sleep(.01)
        preview_fixtures = []
        if os.environ.get('ARTIFACT_TEST_RENDERER_IMAGE'):
            from kestrel_sovereign.artifacts.preview import encode_preview
            from pypdf import PdfWriter
            import struct
            raster = encode_preview(b'KAP1' + struct.pack('!II', 64, 32) + b'\xff\0\0' * (64 * 32)).png
            pdf = BytesIO()
            writer = PdfWriter()
            writer.add_blank_page(width=720, height=576)
            writer.write(pdf)
            preview_fixtures = [
                {'name': 'bounded.png', 'mimeType': 'image/png', 'base64': base64.b64encode(raster).decode()},
                {'name': 'bounded.pdf', 'mimeType': 'application/pdf', 'base64': base64.b64encode(pdf.getvalue()).decode()},
            ]
        child = await asyncio.create_subprocess_exec(
            'node', 'tests/frontend/artifact_product.browser.cjs',
            cwd=project_root,
            env={**os.environ, 'ARTIFACT_TEST_URL': f'http://127.0.0.1:{port}', 'ARTIFACT_TEST_KEY': key,
                 'ARTIFACT_TEST_PREVIEW_FIXTURES': json.dumps(preview_fixtures)},
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(child.communicate(), 90)
        except BaseException:
            child.kill()
            await child.communicate()
            raise
        assert child.returncode == 0, (stdout + stderr).decode()
        assert '"verdict":"PASS"' in stdout.decode()
        print(stdout.decode(), end="")
    finally:
        if runner is not None:
            runner.should_exit = True
        if serving is not None:
            await asyncio.wait_for(serving, 15)
        sock.close()
        server._unmount_feature_routers(app)
        app.router.lifespan_context = lifespan
        await shutdown_fixture_agent(agent)
        await llm.close()
        assert serving is None or serving.done()
        assert sock.fileno() == -1
