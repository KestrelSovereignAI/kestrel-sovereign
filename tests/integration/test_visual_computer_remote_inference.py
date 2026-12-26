"""Opt-in visual product with REMOTE inference: the same run, a cloud model.

The browser, its pixels and the published document stay on an isolated,
disposable Docker daemon as in the local fixture. Only the planning call
leaves the host, from the host's own inference router, to one explicitly named
route and model with nothing to fall back to. No credential enters the
browser environment. Use synthetic pages only: the screenshot is sent to the
named provider.

Opt in with all of:

- ``KESTREL_VISUAL_TEST_REMOTE_ROUTE``: the route, e.g. ``openai:plan``. Only
  routes in ``visual_remote_checks.REMOTE_ROUTE_ADAPTERS`` are accepted.
- ``KESTREL_VISUAL_TEST_REMOTE_MODEL``: the model that route must serve.
- ``KESTREL_VISUAL_TEST_EVIDENCE`` and ``KESTREL_VISUAL_TEST_DOCKER_SOCKET``,
  as for the local fixture.

The agent's own privacy mode must permit cloud processing: the fixture never
grants it. Before the real plan, the run proves local-only still refuses: with
the agent's processing set to ``local``, planning must be refused
(``visual_unsupported``) with no inference call at all. Then, with processing
put back, every inference call during planning must name the route and model,
and at least one must succeed. Once the run returns, each of those checks must
have recorded its result, so a shared run that skipped one cannot pass.
Both read the ``llm.usage`` lines the inference router logs. The positive
check also guards the refusal check: if those lines stopped being observed,
the refusal would pass on no calls, but planning would then record none.
Covers only the inference half of #3703 gate 3; a remote environment and
artifact transfer are separate. Meridian ruling rv-ki82-1 (internal#82).
"""
import json
import logging
import os
from pathlib import Path
from uuid import uuid4

import pytest

from tests.integration.visual_product_run import InferenceUnderTest, isolate_environment, run_visual_product
from tests.integration.visual_remote_checks import (
    USAGE_LOGGER,
    UsageRecords,
    check_callbacks_recorded,
    check_cloud_permitted,
    check_local_only_refusal,
    check_served_by,
    remote_llm_config,
    require_observable,
    summarize,
)


@pytest.mark.asyncio
async def test_real_remote_inference_visual_product(tmp_path, monkeypatch):
    route = os.environ.get("KESTREL_VISUAL_TEST_REMOTE_ROUTE")
    model = os.environ.get("KESTREL_VISUAL_TEST_REMOTE_MODEL")
    destination = os.environ.get("KESTREL_VISUAL_TEST_EVIDENCE")
    docker_socket = os.environ.get("KESTREL_VISUAL_TEST_DOCKER_SOCKET")
    if not route or not model or not destination or not docker_socket:
        pytest.skip("Requires an explicit remote route and model, a private evidence directory "
                    "and the socket of an isolated, disposable Docker daemon")
    llm_config = remote_llm_config(route, model)
    output = Path(destination)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    identity = uuid4().hex
    custody = {"identity":identity,"route":route,"model":model,
               "scope":"real keyed host and Docker visual product with remote inference",
               "image_id":None,"session_id":None,"physical_cleanup_confirmed":False,"cognitive_task":False}
    def record():
        (output/"custody.json").write_text(json.dumps(custody,indent=2)+"\n")
    record()
    key = isolate_environment(tmp_path, monkeypatch)

    usage = UsageRecords()
    usage_logger = logging.getLogger(USAGE_LOGGER)
    planning_from = None

    def cloud_permitted(agent):
        mode, processing = agent.privacy_mode.value, agent.privacy_config.processing
        custody["privacy_permits_cloud"] = {"mode": mode, "processing": processing}
        record()
        check_cloud_permitted(mode, processing)

    async def refuse_while_local(agent, client, plan_url, payload):
        nonlocal planning_from
        require_observable(usage_logger)
        # Only the processing dimension, which the planner reads at each call,
        # is flipped, and then put back. A full privacy-mode transition would
        # also move storage in the middle of the session.
        permitted = agent.privacy_config.processing
        agent.privacy_config.processing = "local"
        before = len(usage.records)
        try:
            refused = await client.post(plan_url, json=payload)
        finally:
            agent.privacy_config.processing = permitted
        calls = usage.records[before:]
        try:
            body = refused.json()
        except ValueError:
            body = refused.text[:500]
        custody["local_only_refusal"] = {"status": refused.status_code, "body": body, "calls": summarize(calls)}
        record()
        check_local_only_refusal(refused.status_code, body, calls)
        planning_from = len(usage.records)

    def served_by_named_route(evidence):
        if planning_from is None:
            raise AssertionError("the plan was checked before local_only_refusal ran")
        calls = usage.records[planning_from:]
        evidence["inference_calls"] = summarize(calls)
        check_served_by(calls, route, model)

    inference = InferenceUnderTest(
        visual_model=f"{route}/{model}",
        llm_config=llm_config,
        configure_agent=cloud_permitted,
        before_plan=refuse_while_local,
        after_plan=served_by_named_route,
    )
    # ``setLevel``, not the attribute: it also clears the loggers' cached
    # answers to "is INFO enabled?".
    level = usage_logger.level
    usage_logger.setLevel(logging.INFO)
    usage_logger.addHandler(usage)
    try:
        await run_visual_product(tmp_path, monkeypatch, inference=inference, key=key, docker_socket=docker_socket,
                                 output=output, identity=identity, custody=custody, record=record)
    finally:
        usage_logger.removeHandler(usage)
        usage_logger.setLevel(level)
    check_callbacks_recorded(custody)
