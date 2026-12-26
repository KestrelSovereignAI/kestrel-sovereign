"""Opt-in actual keyed host, Docker pixels, local vision and durable output.

Only an explicitly named already installed LOCAL Ollama model is used. This
test provisions no cloud resource and never downloads model weights. It is
the witness that local-only refuses remote models: the host's only route is
the local one, and the model must have no remote host. Remote inference has
its own fixture (``test_visual_computer_remote_inference.py``).

Run it only against an isolated, disposable Docker daemon that no other client
changes from the first build snapshot through cleanup, named explicitly by
``KESTREL_VISUAL_TEST_DOCKER_SOCKET``. There is no default socket. Cleanup
detects, but cannot prevent, the run's tag being moved to another image
between its inspection and its removal. Only control of the image store makes
that removal safe. See ``tests/integration/visual_fixture_custody.py``.
"""
import json
import os
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from tests.integration.visual_product_run import InferenceUnderTest, isolate_environment, run_visual_product


@pytest.mark.asyncio
async def test_real_local_visual_product(tmp_path, monkeypatch):
    model = os.environ.get("KESTREL_VISUAL_TEST_LOCAL_MODEL")
    destination = os.environ.get("KESTREL_VISUAL_TEST_EVIDENCE")
    docker_socket = os.environ.get("KESTREL_VISUAL_TEST_DOCKER_SOCKET")
    if not model or not destination or not docker_socket:
        pytest.skip("Requires an explicit installed local vision model, a private evidence directory "
                    "and the socket of an isolated, disposable Docker daemon")
    output = Path(destination)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    identity = uuid4().hex
    custody = {"identity":identity,"model":model,"scope":"real local keyed host and Docker visual product",
               "image_id":None,"session_id":None,"physical_cleanup_confirmed":False,"cognitive_task":False}
    def record():
        (output/"custody.json").write_text(json.dumps(custody,indent=2)+"\n")
    record()
    key = isolate_environment(tmp_path, monkeypatch)
    async with httpx.AsyncClient(trust_env=False,timeout=5) as local:
        tags=(await local.get("http://127.0.0.1:11434/api/tags")).json()["models"]
        installed=next(item for item in tags if item["name"]==model)
        assert not installed.get("remote_host") and not installed.get("remote_model")
        shown=(await local.post("http://127.0.0.1:11434/api/show",json={"model":model})).json()
        assert "vision" in shown.get("capabilities",[]) and not shown.get("remote_host") and not shown.get("remote_model")
        custody["model_digest"]=installed["digest"]
        custody["model_capabilities"]=shown["capabilities"]
    inference = InferenceUnderTest(
        visual_model=f"ollama:local/{model}",
        visual_request_options={"raw":{"format":"json","think":False,"keep_alive":0,
                                       "options":{"num_ctx":8192,"temperature":0}}},
        llm_config={"route_priority":["ollama:local"],"vendors":{"ollama":{"is_cloud":False,
            "routes":{"local":{"adapter":"OllamaAdapter","host":"http://127.0.0.1:11434",
                                "model":model,"max_output_tokens":1024}}}}},
    )
    await run_visual_product(tmp_path, monkeypatch, inference=inference, key=key, docker_socket=docker_socket,
                             output=output, identity=identity, custody=custody, record=record)
