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

A second test gives the evidence of rulings rv-4670-1 (condition 4) and
rv-4770-1 (condition 7). Another client moves the run's tag, or adds a
reference to the run's image, from the ``before_removal`` hook, so between
the helper's inspection and its removal, using the docker CLI as such a
client would; where it must act inside the window whose events the helper
reads, it acts just before the run's ``image rm``, through a wrapper around
the boundary that also injects an unreadable event stream. It runs after the
first test, which needs a daemon that has not yet pulled the base.
"""
import json
import os
import subprocess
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
    assert isinstance(custody["image_removal"]["events_since"], str)  # rv-4770-1: the daemon's clock.
    assert "kept" not in custody["image_removal"]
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


def _another_client(socket, config, *arguments):
    """The docker CLI on the same daemon, outside the helper's boundary."""
    subprocess.run(["docker", "--config", str(config), "--host", f"unix://{socket}", *arguments],
                   check=True, capture_output=True)


async def _build_run(boundary, context):
    from kestrel_sovereign.visual_computer.docker import LABEL

    identity = uuid4().hex
    tag = "kestrel-custody-4670:" + identity
    window = await BuildWindow.open(boundary)
    await boundary.invoke(build_arguments(LABEL, identity, tag, context), timeout=600)
    await window.close(boundary)
    return identity, tag, window


class _InsideTheEventWindow:
    """The boundary, with another client acting just before the run's ``image rm``.

    That is inside the window of events the helper reads (from its clock read
    before the removal to its refusal). ``events_failure``, when set, is
    raised in place of reading the daemon's events.
    """

    def __init__(self, boundary, tag, act=None, events_failure=None):
        self.boundary, self.tag, self.act, self.events_failure = boundary, tag, act, events_failure

    async def invoke(self, arguments, **options):
        if arguments[:2] == ["image", "rm"] and arguments[-1] == self.tag and self.act is not None:
            act, self.act = self.act, None
            act()
        if arguments[0] == "events" and self.events_failure is not None:
            raise self.events_failure
        return await self.boundary.invoke(arguments, **options)


async def _daemon_time(boundary):
    return (await boundary.invoke(["info", "--format", "{{.SystemTime}}"])).decode().strip()


async def _events(boundary, since, until):
    output = await boundary.invoke(["events", "--since", since, "--until", until, "--format", "{{json .}}"])
    return [json.loads(line) for line in output.decode().splitlines() if line.strip()]


def _moved(image_id, other):
    return (f"the run's tag is gone, its image {image_id} is still present, and nothing was deleted: the daemon's"
            f" untag event shows the tag had moved to image {other}, which lost it (#4770)")


STILL_NAMED = "the daemon's untag event shows the tag still named it when removed, and the daemon kept it"


async def _retire_refused(boundary, identity, tag, window, as_the_removal_starts, record, custody):
    """Retire into ``custody``, already in the evidence, so each write while it runs records it."""
    from kestrel_sovereign.visual_computer.docker import LABEL

    custody.update({"image_id": None, "forced_cleanup_containers": []})

    def before_removal(resource):
        record()
        if resource == "image":
            as_the_removal_starts()

    try:
        with pytest.raises(RuntimeError, match="refusing cleanup"):
            await retire_fixture_resources(boundary, label=LABEL, identity=identity, tag=tag, custody=custody,
                                           window=window, before_removal=before_removal, force_containers=True)
    finally:
        record()


@pytest.mark.asyncio
async def test_a_moved_tag_on_a_real_daemon(tmp_path):
    """rv-4670-1 condition 4 and rv-4770-1 condition 7: what tells a moved tag apart from the other causes."""
    socket = os.environ.get("KESTREL_VISUAL_TEST_DOCKER_SOCKET")
    destination = os.environ.get("KESTREL_VISUAL_TEST_EVIDENCE")
    if not socket or not destination:
        pytest.skip("Requires the socket of an isolated, disposable Docker daemon and a private evidence directory")
    from kestrel_sovereign.visual_computer.docker import DockerBoundary

    output = Path(destination) / "moved-tag"
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    boundary = DockerBoundary(socket)
    evidence = {"image_store": await image_store(boundary)}

    def record():
        (output / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")

    config = tmp_path / "another-client"
    config.mkdir()
    context = tmp_path / "context"
    context.mkdir()
    (context / "Dockerfile").write_text(DOCKERFILE)
    containerd = evidence["image_store"]["driver_type"] == "io.containerd.snapshotter.v1"

    # rv-4770-1 condition 7, last case: moving the tag emits a tag event for the image that receives it,
    # and no untag for the run's image, so the "sole untag" rule holds.
    identity, tag, window = await _build_run(boundary, context)
    run_image = (await _inspect(boundary, tag))["Id"]
    keep = "kestrel-custody-keep:" + identity
    _another_client(socket, config, "tag", BASE, keep)
    receiving = (await _inspect(boundary, keep))["Id"]
    since = await _daemon_time(boundary)
    _another_client(socket, config, "tag", keep, tag)
    until = await _daemon_time(boundary)
    moving = evidence["events_of_moving_the_tag"] = {"run_image": run_image, "receiving_image": receiving,
                                                       "events": await _events(boundary, since, until)}
    record()
    assert [(event["Type"], event["Action"], event["Actor"]["ID"]) for event in moving["events"]
            if event["Type"] == "image"] == [("image", "tag", receiving)]

    # The tag moves to an image that keeps another tag: nothing is deleted, and the untag event names that image.
    identity, tag, window = await _build_run(boundary, context)
    keep = "kestrel-custody-keep:" + identity
    _another_client(socket, config, "tag", BASE, keep)
    keeping = (await _inspect(boundary, keep))["Id"]
    custody = evidence["moved_to_an_image_that_keeps_another_tag"] = {}
    await _retire_refused(boundary, identity, tag, window, lambda: _another_client(socket, config, "tag", keep, tag),
                          record, custody)
    record()
    assert custody["image_removal"]["removed"] == []
    kept = custody["image_removal"]["kept"]
    assert (kept["references"], kept["children"], kept["events"]["attributed"]) == ([], [], keeping)
    assert custody["cleanup_refusals"][-1] == _moved(custody["image_id"], keeping)
    assert custody["owned_images_left"] == [custody["image_id"]]
    assert keep in (await _inspect(boundary, keep))["RepoTags"]

    # Another client untags an image of its own inside the window. On containerd the events tell its untag
    # apart by name; on classic both untags are named by ID, so none is attributed and both are listed.
    identity, tag, window = await _build_run(boundary, context)
    keep = "kestrel-custody-keep:" + identity
    _another_client(socket, config, "tag", BASE, keep)
    keeping = (await _inspect(boundary, keep))["Id"]
    theirs_context = tmp_path / ("theirs-" + identity)
    theirs_context.mkdir()
    (theirs_context / "Dockerfile").write_text(f"FROM {BASE}\nRUN echo theirs > /theirs\n")
    theirs_tag = "kestrel-custody-theirs:" + identity
    await boundary.invoke(["build", "--force-rm", "--no-cache", "--tag", theirs_tag, str(theirs_context)], timeout=600)
    theirs = (await _inspect(boundary, theirs_tag))["Id"]
    _another_client(socket, config, "tag", theirs_tag, theirs_tag + "-b")

    def another_client_inside_the_window():
        _another_client(socket, config, "tag", keep, tag)
        _another_client(socket, config, "image", "rm", theirs_tag + "-b")

    custody = evidence["another_clients_untag_inside_the_window"] = {}
    await _retire_refused(_InsideTheEventWindow(boundary, tag, another_client_inside_the_window), identity, tag,
                          window, lambda: None, record, custody)
    record()
    events = custody["image_removal"]["kept"]["events"]
    if containerd:
        assert events["attributed"] == keeping
        assert custody["cleanup_refusals"][-1] == _moved(custody["image_id"], keeping)
    else:
        assert events["attributed"] is None
        assert custody["cleanup_refusals"][-1].endswith(
            "the run could not name that image: no untag event named the run's tag, and 2 fell in the window, so"
            f" none was the only one; candidates {sorted([keeping, theirs])} (#4770)")

    # The daemon's events cannot be read (injected): today's "possible" wording, and the same outcome.
    from kestrel_sdk.resources import ResourceOutcomeUnknown

    identity, tag, window = await _build_run(boundary, context)
    keep = "kestrel-custody-keep:" + identity
    _another_client(socket, config, "tag", BASE, keep)
    custody = evidence["events_unreadable"] = {}
    unreadable = _InsideTheEventWindow(boundary, tag, events_failure=ResourceOutcomeUnknown("injected"))
    await _retire_refused(unreadable, identity, tag, window, lambda: _another_client(socket, config, "tag", keep, tag),
                          record, custody)
    record()
    assert len(custody["cleanup_refusals"]) == 2 and custody["image_removal"]["removed"] == []
    assert custody["cleanup_refusals"][-1].endswith(
        ": consistent with the tag having moved to another image, which lost it; the run could not name that image:"
        " the daemon's events could not be read (ResourceOutcomeUnknown('injected')) (#4770)")

    # The tag moves to an image with no other tag: Docker deletes it, and the list check names it.
    identity, tag, window = await _build_run(boundary, context)
    only = "kestrel-custody-only:" + identity
    other_context = tmp_path / "other"
    other_context.mkdir()
    (other_context / "Dockerfile").write_text(f"FROM {BASE}\nRUN echo other > /other\n")
    await boundary.invoke(["build", "--force-rm", "--no-cache", "--tag", only, str(other_context)], timeout=600)
    other = (await _inspect(boundary, only))["Id"]

    def move_to_its_last_tag():
        _another_client(socket, config, "tag", only, tag)
        _another_client(socket, config, "image", "rm", only)

    custody = evidence["moved_to_an_image_with_no_other_tag"] = {}
    await _retire_refused(boundary, identity, tag, window, move_to_its_last_tag, record, custody)
    record()
    assert custody["image_removal"]["removed"] == [other]
    assert custody["cleanup_refusals"][0] == f"the removal reached beyond the run: removed {[other]}"
    assert "kept" not in custody["image_removal"]

    # Another reference on the run's image: it is kept, and the reference is named.
    identity, tag, window = await _build_run(boundary, context)
    extra = "kestrel-custody-extra:" + identity
    custody = evidence["run_image_with_another_reference"] = {}
    await _retire_refused(boundary, identity, tag, window, lambda: _another_client(socket, config, "tag", tag, extra),
                          record, custody)
    record()
    assert custody["image_removal"]["removed"] == []
    assert extra in custody["image_removal"]["kept"]["references"]
    assert custody["image_removal"]["kept"]["events"]["attributed"] == custody["image_id"]
    assert f"{STILL_NAMED}; it has other references" in custody["cleanup_refusals"][-1]

    # An image built from the run's image. Measured: the classic store deletes nothing and keeps the
    # run's image for it; the containerd store also keeps it but deletes its parent step.
    identity, tag, window = await _build_run(boundary, context)
    child_context = tmp_path / "child"
    child_context.mkdir()
    (child_context / "Dockerfile").write_text(f"FROM {tag}\nRUN echo child > /child\n")
    child_tag = "kestrel-custody-child:" + identity
    await boundary.invoke(["build", "--force-rm", "--no-cache", "--tag", child_tag, str(child_context)],
                          timeout=600)
    child = (await _inspect(boundary, child_tag))["Id"]
    custody = evidence["run_image_with_a_child"] = {}
    await _retire_refused(boundary, identity, tag, window, lambda: None, record, custody)
    record()
    assert sorted(custody["owned_images_left"]) == sorted([custody["image_id"], child])
    if evidence["image_store"]["driver_type"] == "io.containerd.snapshotter.v1":
        assert custody["image_removal"]["removed"] and custody["image_id"] not in custody["image_removal"]["removed"]
        assert "kept" not in custody["image_removal"]
    else:
        assert custody["image_removal"]["removed"] == []
        kept = custody["image_removal"]["kept"]
        assert (kept["references"], kept["children"], kept["events"]["attributed"]) == ([], [child],
                                                                                     custody["image_id"])
        assert custody["cleanup_refusals"][-1].endswith(f"{STILL_NAMED}; it has images built from it {[child]},"
                                                        " which can keep it")
