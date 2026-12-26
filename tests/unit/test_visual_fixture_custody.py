"""Cleanup of the visual product fixture's own Docker resources, against a scripted daemon.

The daemon models what Docker 29.10.2's legacy builder was measured to leave
behind (see ``tests/integration/visual_fixture_custody.py``).
"""

import json

import pytest
from kestrel_sdk.resources import ResourceNotFound

from tests.integration.visual_fixture_custody import (
    BuildWindow,
    build_arguments,
    retire_fixture_resources,
)

LABEL = "io.kestrel.visual-computer"
IDENTITY = "a" * 32
TAG = "kestrel-visual-host-proof:" + IDENTITY
PROOF = {LABEL + ".proof": IDENTITY}


def _id(name):
    return "sha256:" + name.ljust(64, "0")


class Daemon:
    """Images with tags, labels and parents; containers with an image and labels.

    As measured on 29.10.2, listing without ``-a`` hides untagged images.
    """

    def __init__(self):
        self.images = {}
        self.containers = {}
        self.commands = []

    def image(self, name, *, tags=(), labels=None, parent=None, history="RUN step"):
        image_id = _id(name)
        self.images[image_id] = {"tags": list(tags), "labels": labels, "parent": parent, "history": history}
        return image_id

    def container(self, name, image, labels):
        self.containers[name.ljust(64, "c")] = {"image": image, "labels": labels}

    def _resolve(self, reference):
        if reference in self.images:
            return reference
        return next((image_id for image_id, image in self.images.items() if reference in image["tags"]), None)

    def _descends(self, image_id, ancestor):
        while image_id is not None:
            if image_id == ancestor:
                return True
            image_id = self.images.get(image_id, {}).get("parent")
        return False

    def _remove_untagged_chain(self, image_id):
        while image_id is not None and not self.images[image_id]["tags"]:
            if any(other["parent"] == image_id for other in self.images.values()):
                return
            parent = self.images.pop(image_id)["parent"]
            image_id = parent

    async def invoke(self, arguments, **_options):
        self.commands.append(list(arguments))
        if arguments[:2] == ["image", "ls"]:
            listed = arguments[2] == "-aq"
            assert arguments[2:4] in (["-aq", "--no-trunc"], ["-q", "--no-trunc"]), arguments
            selected = {i: m for i, m in self.images.items() if listed or m["tags"]}
            if arguments[4:6] and arguments[4] == "--filter":
                key, value = arguments[5].removeprefix("label=").split("=", 1)
                selected = {i: m for i, m in selected.items() if (m["labels"] or {}).get(key) == value}
            return "\n".join(selected).encode()
        if arguments[:4] == ["ps", "-aq", "--no-trunc", "--filter"]:
            kind, value = arguments[4].split("=", 1)
            if kind == "label":
                key, wanted = value.split("=", 1)
                found = [c for c, m in self.containers.items() if (m["labels"] or {}).get(key) == wanted]
            else:
                found = [c for c, m in self.containers.items() if self._descends(m["image"], value)]
            return "\n".join(found).encode()
        if arguments[:2] == ["image", "inspect"]:
            image_id = self._resolve(arguments[2])
            if image_id is None:
                raise ResourceNotFound("docker_resource_absent")
            image = self.images[image_id]
            return json.dumps([{"Id": image_id, "RepoTags": image["tags"],
                                "Config": {"Labels": image["labels"]}}]).encode()
        if arguments[:2] == ["image", "history"]:
            return (self.images[arguments[-1]]["history"] + "\n").encode()
        if arguments[:3] == ["container", "rm", "--force"]:
            del self.containers[arguments[3]]
            return b""
        if arguments[:2] == ["image", "rm"]:
            image_id = self._resolve(arguments[2])
            if any(self._descends(m["image"], image_id) for m in self.containers.values()):
                raise RuntimeError("conflict: image is being used by a container")
            self.images[image_id]["tags"].remove(arguments[2])
            self._remove_untagged_chain(image_id)
            return b""
        raise AssertionError(f"unexpected docker command {arguments}")

    async def inspect(self, container):
        if container not in self.containers:
            raise ResourceNotFound("docker_resource_absent")
        record = self.containers[container]
        return {"Id": container, "Image": record["image"], "Config": {"Labels": record["labels"]}}


def _custody(image_id=None):
    return {"image_id": image_id, "forced_cleanup_containers": []}


async def _retire(daemon, custody, window):
    return await retire_fixture_resources(daemon, label=LABEL, identity=IDENTITY, tag=TAG,
                                          custody=custody, window=window)


def test_the_build_removes_a_failed_steps_container():
    """Measured: without --force-rm a failing RUN leaves its container."""
    arguments = build_arguments(LABEL, IDENTITY, TAG, "/context")
    assert arguments[:2] == ["build", "--force-rm"]
    assert arguments[2:] == ["--label", f"{LABEL}.proof={IDENTITY}", "--tag", TAG, "/context"]


@pytest.mark.asyncio
async def test_a_completed_run_removes_its_image_and_intermediates():
    daemon = Daemon()
    base = daemon.image("base", tags=["alpine:3.19"])
    window = await BuildWindow.open(daemon)
    step = daemon.image("step", parent=base)
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=step)
    await window.close(daemon)
    custody = _custody(final)

    assert await _retire(daemon, custody, window) is True
    assert set(daemon.images) == {base}
    assert custody["owned_images_left"] == [] and custody["build_orphan_candidates"] == {}


@pytest.mark.asyncio
async def test_an_image_tagged_after_the_build_timed_out_is_still_found_and_removed():
    """The ID was never recorded; the run's label finds it.

    Still unconfirmed: the build's end was never observed.
    """
    daemon = Daemon()
    window = await BuildWindow.open(daemon)
    final = daemon.image("late", tags=[TAG], labels=PROOF)
    daemon.container("worker", final, {**PROOF, LABEL: "lease"})
    custody = _custody()

    assert await _retire(daemon, custody, window) is False
    assert custody["build_end_observed"] is False
    assert custody["image_id"] == final
    assert final not in daemon.images and not daemon.containers
    assert custody["forced_cleanup_containers"] == ["worker".ljust(64, "c")]


@pytest.mark.asyncio
async def test_a_timed_out_builds_committed_step_is_recorded_not_removed():
    daemon = Daemon()
    window = await BuildWindow.open(daemon)
    orphan = daemon.image("orphan", history="/bin/sh -c pip install --require-hashes -r requirements.txt")
    custody = _custody()

    assert await _retire(daemon, custody, window) is False
    assert custody["build_orphan_candidates"] == {orphan: "/bin/sh -c pip install --require-hashes -r requirements.txt"}
    assert orphan in daemon.images
    assert not any(command[:2] == ["image", "rm"] for command in daemon.commands)


@pytest.mark.asyncio
async def test_an_image_that_appears_after_a_completed_build_is_not_the_builds():
    daemon = Daemon()
    window = await BuildWindow.open(daemon)
    final = daemon.image("final", tags=[TAG], labels=PROOF)
    await window.close(daemon)
    daemon.image("someone-else")

    assert await _retire(daemon, _custody(final), window) is True


@pytest.mark.asyncio
async def test_images_that_existed_before_the_build_are_never_candidates():
    daemon = Daemon()
    daemon.image("dangling-before")
    window = await BuildWindow.open(daemon)
    await window.close(daemon)
    custody = _custody()

    assert await _retire(daemon, custody, window) is True
    assert custody["build_orphan_candidates"] == {}


@pytest.mark.asyncio
async def test_a_tagged_image_from_another_workload_is_not_a_candidate():
    daemon = Daemon()
    window = await BuildWindow.open(daemon)
    daemon.image("other", tags=["someone/else:latest"])
    custody = _custody()

    await _retire(daemon, custody, window)
    assert custody["build_orphan_candidates"] == {}


class LateCommit(Daemon):
    """A step commits just after the cleanup's own scan of the build window."""

    armed = False

    async def invoke(self, arguments, **options):
        reply = await super().invoke(arguments, **options)
        if self.armed and arguments == ["image", "ls", "-aq", "--no-trunc"]:
            self.armed = False
            self.image("late-step")
        return reply


@pytest.mark.asyncio
async def test_an_unfinished_build_is_never_confirmed_even_when_nothing_is_seen():
    """Review P1: a commit after the last scan is invisible to it."""
    daemon = LateCommit()
    window = await BuildWindow.open(daemon)
    daemon.armed = True
    custody = _custody()

    assert await _retire(daemon, custody, window) is False
    assert custody["build_orphan_candidates"] == {} and _id("late-step") in daemon.images
    assert custody["build_end_observed"] is False


@pytest.mark.asyncio
async def test_a_build_that_never_started_has_nothing_to_scan():
    daemon = Daemon()
    daemon.image("dangling")
    custody = _custody()

    assert await _retire(daemon, custody, None) is True
    assert custody["build_orphan_candidates"] == {}


@pytest.mark.asyncio
async def test_a_container_with_the_label_on_a_foreign_image_is_refused():
    daemon = Daemon()
    final = daemon.image("final", tags=[TAG], labels=PROOF)
    foreign = daemon.image("foreign", tags=["other:1"])
    daemon.container("impostor", foreign, PROOF)

    custody = _custody(final)
    with pytest.raises(RuntimeError, match="not proven this run's"):
        await _retire(daemon, custody, None)
    assert "impostor".ljust(64, "c") in daemon.containers
    # Recorded before the refusal is raised; the run's image stays with it.
    assert custody["owned_images_left"] == [final] and final in daemon.images
    assert custody["cleanup_refusals"] == ["container " + "impostor".ljust(64, "c")[:12] + ": not proven this run's"]


@pytest.mark.asyncio
async def test_a_container_of_the_image_without_the_label_is_refused():
    daemon = Daemon()
    final = daemon.image("final", tags=[TAG], labels=PROOF)
    daemon.container("unlabelled", final, {})

    custody = _custody(final)
    with pytest.raises(RuntimeError, match="not proven this run's"):
        await _retire(daemon, custody, None)
    assert "unlabelled".ljust(64, "c") in daemon.containers
    assert custody["owned_images_left"] == [final]


@pytest.mark.asyncio
async def test_a_tag_moved_to_an_unlabelled_image_is_refused():
    daemon = Daemon()
    daemon.image("moved", tags=[TAG])

    custody = _custody()
    with pytest.raises(RuntimeError, match="without the run's label"):
        await _retire(daemon, custody, None)
    assert _id("moved") in daemon.images
    assert custody["owned_images_left"] == [] and "build_orphan_candidates" in custody


@pytest.mark.asyncio
async def test_a_tag_moved_to_another_labelled_image_is_refused():
    daemon = Daemon()
    recorded = daemon.image("recorded", labels=PROOF)
    daemon.image("other", tags=[TAG], labels=PROOF)

    with pytest.raises(RuntimeError, match="names a different image"):
        await _retire(daemon, _custody(recorded), None)
    assert _id("other") in daemon.images


@pytest.mark.asyncio
async def test_an_image_another_tag_still_holds_leaves_cleanup_unconfirmed():
    """Removing the run's tag is not removing the image."""
    daemon = Daemon()
    final = daemon.image("final", tags=[TAG, "kept:1"], labels=PROOF)
    custody = _custody(final)

    assert await _retire(daemon, custody, None) is False
    assert custody["owned_images_left"] == [final]


@pytest.mark.asyncio
async def test_an_image_that_lost_its_tag_is_still_found_and_kept_unconfirmed():
    """Someone else removed the run's tag; the labelled image still exists, untagged.

    It is found by its label, and is not removed: removal by ID is not adopted.
    """
    daemon = Daemon()
    final = daemon.image("final", labels=PROOF)
    custody = _custody(final)

    assert await _retire(daemon, custody, None) is False
    assert custody["owned_images_left"] == [final]
    assert final in daemon.images
