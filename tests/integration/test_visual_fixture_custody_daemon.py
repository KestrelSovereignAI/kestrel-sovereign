"""Opt-in: the custody helper's removal check against a real Docker daemon.

Ruling rv-4674-1, condition 5: on each image store, the image-list check
passes a correct removal and catches a real deletion beyond the run.

Run it once on a classic-store daemon and once on a containerd-store daemon.
Each must be an isolated, disposable daemon that no other client uses during
the run. Opt in with both of:

- ``KESTREL_VISUAL_TEST_DOCKER_SOCKET``: that daemon's unix socket;
- ``KESTREL_VISUAL_TEST_EVIDENCE``: a new private directory for the record,
  which names the daemon's image store.

It builds small images ``FROM`` ``alpine:3.19`` pinned by digest, as the
fixture's base is, through ``DockerBoundary``, so the daemon's legacy builder
runs them, as for the fixture. Two checks:

- A completed ``--no-cache`` build, retired through
  ``retire_fixture_resources`` as the fixture does, is confirmed: the images
  that disappeared are exactly the proven ones. The base is pulled during
  that build, as on the fixture's disposable daemon; it stops the parent
  walk and is recorded as arrived, not as an orphan, on either store.
- A removal that prunes a cached step from an earlier build is caught as a
  deletion beyond the run. The helper never issues that removal itself (it
  uses ``--no-prune`` when a parent is unproven), so this check issues it
  through ``remove_and_compare``, the check the helper runs.
"""
import json
import os
from pathlib import Path
from uuid import uuid4

import pytest

from scripts.visual_build_custody import (
    BuildWindow,
    build_arguments,
    image_store,
    remove_and_compare,
    retire_fixture_resources,
)

# Pinned by digest, as the fixture's own base is: on the classic store such a
# pull keeps only the digest, no tag (review P1 on #4674).
BASE = "alpine:3.19@sha256:6baf43584bcb78f2e5847d1de515f23499913ac9f12bdf834811a3145eb11ca1"
DOCKERFILE = f"FROM {BASE}\nRUN echo one > /one\nRUN echo two > /two\n"


async def _inspect(boundary, reference):
    return json.loads(await boundary.invoke(["image", "inspect", reference]))[0]


@pytest.mark.asyncio
async def test_the_removal_check_on_a_real_daemon(tmp_path):
    socket = os.environ.get("KESTREL_VISUAL_TEST_DOCKER_SOCKET")
    destination = os.environ.get("KESTREL_VISUAL_TEST_EVIDENCE")
    if not socket or not destination:
        pytest.skip("Requires the socket of an isolated, disposable Docker daemon and a private evidence directory")
    from kestrel_sovereign.visual_computer.docker import LABEL, DockerBoundary

    output = Path(destination)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    boundary = DockerBoundary(socket)
    evidence = {"image_store": await image_store(boundary)}

    def record():
        (output / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")

    record()
    context = tmp_path / "context"
    context.mkdir()
    (context / "Dockerfile").write_text(DOCKERFILE)

    # A correct removal, as the fixture retires its run.
    identity = uuid4().hex
    tag = "kestrel-custody-check:" + identity
    window = await BuildWindow.open(boundary)
    await boundary.invoke(build_arguments(LABEL, identity, tag, context), timeout=600)
    await window.close(boundary)
    custody = {"image_id": None, "forced_cleanup_containers": []}
    evidence["correct_removal"] = custody
    try:
        confirmed = await retire_fixture_resources(boundary, label=LABEL, identity=identity, tag=tag,
                                                   custody=custody, window=window,
                                                   before_removal=lambda resource: record(),
                                                   force_containers=True)
    finally:
        record()
    assert confirmed is True
    assert custody["cleanup_refusals"] == []
    assert custody["image_removal"]["removed"] == custody["image_removal"]["proven"]
    assert custody["image_id"] in custody["image_removal"]["removed"]
    assert custody["build_orphan_candidates"] == {}
    [base] = custody["referenced_images_arrived_during_build"]
    assert base not in custody["prunable_parents"]

    # An earlier build leaves its first step behind, untagged, as cache.
    earlier = "kestrel-custody-earlier:" + identity
    await boundary.invoke(["build", "--force-rm", "--no-cache", "--tag", earlier, str(context)], timeout=600)
    cached = (await _inspect(boundary, earlier))["Parent"]
    await boundary.invoke(["image", "rm", "--no-prune", earlier])
    assert (await _inspect(boundary, cached))["RepoTags"] == []

    # The run's build reuses it; removing the run's tag with pruning takes it too.
    identity = uuid4().hex
    tag = "kestrel-custody-check:" + identity
    window = await BuildWindow.open(boundary)
    await boundary.invoke(["build", "--force-rm", "--label", f"{LABEL}.proof={identity}", "--tag", tag,
                           str(context)], timeout=600)
    await window.close(boundary)
    proven = await window.created(boundary)
    assert cached not in proven
    refusals = []
    evidence["removal_beyond_the_run"] = {"cached_step": cached, "refusals": refusals}
    try:
        evidence["removal_beyond_the_run"]["removal"] = await remove_and_compare(
            boundary, ["image", "rm", tag], proven, refusals)
    finally:
        record()
    assert refusals == [f"the removal reached beyond the run: removed {[cached]}"]
