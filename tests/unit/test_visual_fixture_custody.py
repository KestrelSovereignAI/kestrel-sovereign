"""Cleanup of the visual product fixture's own Docker resources, against a scripted daemon.

The daemon models what Docker 29.10.2's legacy builder was measured to leave
behind (see ``scripts/visual_build_custody.py``).
"""

import copy
from datetime import UTC, timedelta, timezone

import pytest
from kestrel_sdk.resources import ResourceOutcomeUnknown

from scripts.visual_build_custody import (
    BuildWindow,
    build_arguments,
    image_store,
    retire_fixture_resources,
    retire_keeping_primary_failure,
)
from tests.utils.visual_docker_daemon import Daemon, daemon_time, fake_id

LABEL = "io.kestrel.visual-computer"
IDENTITY = "a" * 32
TAG = "kestrel-visual-host-proof:" + IDENTITY
PROOF = {LABEL + ".proof": IDENTITY}


def _custody(image_id=None):
    return {"image_id": image_id, "forced_cleanup_containers": []}


def _no_record(resource):
    """Tests of what is removed need no custody file."""


async def _retire(daemon, custody, window, *, before_removal=_no_record, force_containers=True):
    return await retire_fixture_resources(daemon, label=LABEL, identity=IDENTITY, tag=TAG,
                                          custody=custody, window=window, before_removal=before_removal,
                                          force_containers=force_containers)


def test_the_build_removes_a_failed_steps_container_and_reuses_no_older_image():
    """Measured: without --force-rm a failing RUN leaves its container, and a
    cached step reused from before the run is pruned with the run's image."""
    arguments = build_arguments(LABEL, IDENTITY, TAG, "/context")
    assert arguments[:3] == ["build", "--force-rm", "--no-cache"]
    assert arguments[3:] == ["--label", f"{LABEL}.proof={IDENTITY}", "--tag", TAG, "/context"]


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
    assert custody["prunable_parents"] == [step] and custody["unproven_parents"] == []
    since = custody["image_removal"]["events_since"]
    assert custody["image_removal"] == {"command": ["image", "rm", TAG], "untagged": [TAG],
                                        "reported_deleted": [final, step], "removed": sorted([final, step]),
                                        "proven": sorted([final, step]), "events_since": since}
    # rv-4770-1: one clock read, just before the ownership inspection, and no events read on the passing path.
    clock = daemon.commands.index(["info", "--format", "{{.SystemTime}}"])
    assert daemon.commands[clock + 1] == ["image", "inspect", TAG] and since == daemon_time(clock + 1)
    assert not any(command[0] == "events" for command in daemon.commands)
    assert daemon.commands.count(["info", "--format", "{{.SystemTime}}"]) == 1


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
async def test_a_tagged_image_that_arrives_during_the_build_is_recorded_not_an_orphan():
    """A base pulled by the build (or another client's image) is an input: recorded, kept,
    and no bar to confirmation, which covers what the run built."""
    daemon = Daemon()
    window = await BuildWindow.open(daemon)
    base = daemon.image("pulled-base", tags=["mcr.microsoft.com/playwright/python:v1.63.0-noble@sha256:72bd"])
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=base)
    await window.close(daemon)
    custody = _custody(final)

    assert await _retire(daemon, custody, window) is True
    assert custody["build_orphan_candidates"] == {}
    assert custody["referenced_images_arrived_during_build"] == {base: daemon.images[base]["tags"]}
    assert base in daemon.images


class FailsAfterRefusal(Daemon):
    """The label listing after cleanup times out, once a container has been refused."""

    refused = False

    async def inspect(self, container):
        record = await super().inspect(container)
        self.refused = True
        return record

    async def invoke(self, arguments, **options):
        if self.refused and arguments[:2] == ["ps", "-aq"] and arguments[-1].startswith("label="):
            raise TimeoutError("boundary timeout")
        return await super().invoke(arguments, **options)


@pytest.mark.asyncio
async def test_a_refusal_survives_a_later_docker_failure():
    daemon = FailsAfterRefusal()
    final = daemon.image("final", tags=[TAG], labels=PROOF)
    foreign = daemon.image("foreign", tags=["other:1"])
    daemon.container("impostor", foreign, PROOF)
    custody = _custody(final)

    with pytest.raises(TimeoutError):
        await _retire(daemon, custody, None)
    assert custody["cleanup_refusals"] == ["container " + "impostor".ljust(64, "c")[:12] + ": not proven this run's"]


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
    assert custody["build_orphan_candidates"] == {} and fake_id("late-step") in daemon.images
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
    """Docker copies image labels into containers, so this takes an explicit
    label override. The guard is a backstop; isolation is the protection."""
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
    assert fake_id("moved") in daemon.images
    assert custody["owned_images_left"] == [] and "build_orphan_candidates" in custody


@pytest.mark.asyncio
async def test_a_tag_moved_to_another_labelled_image_is_refused():
    daemon = Daemon()
    recorded = daemon.image("recorded", labels=PROOF)
    daemon.image("other", tags=[TAG], labels=PROOF)

    with pytest.raises(RuntimeError, match="names a different image"):
        await _retire(daemon, _custody(recorded), None)
    assert fake_id("other") in daemon.images


@pytest.mark.asyncio
async def test_an_image_another_tag_still_holds_is_refused_not_removed():
    """Removing the run's tag is not removing the image: a proven image left behind is refused (rv-4674-1)."""
    daemon = Daemon()
    final = daemon.image("final", tags=[TAG, "kept:1"], labels=PROOF)
    custody = _custody(final)

    with pytest.raises(RuntimeError, match="left images proven to be the run's"):
        await _retire(daemon, custody, None)
    assert custody["owned_images_left"] == [final]
    assert daemon.images[final]["tags"] == ["kept:1"]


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


@pytest.mark.asyncio
async def test_a_parent_older_than_the_run_is_never_pruned():
    """Nellie's blocker: a reused cached step predates the run.

    The removal keeps parents, the older image survives, and cleanup stays
    unconfirmed because the build reused an image it should not have.
    """
    daemon = Daemon()
    base = daemon.image("base", tags=["alpine:3.19"])
    cached = daemon.image("cached-step", parent=base)
    window = await BuildWindow.open(daemon)
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=cached)
    await window.close(daemon)
    custody = _custody(final)

    assert await _retire(daemon, custody, window) is False
    assert cached in daemon.images and final not in daemon.images
    assert custody["unproven_parents"] == [cached]
    assert custody["image_removal"]["command"] == ["image", "rm", "--no-prune", TAG]


@pytest.mark.asyncio
async def test_a_tag_moved_just_before_removal_is_caught_and_recorded():
    """The tag names another image between the inspection and the removal."""
    daemon = Daemon()
    window = await BuildWindow.open(daemon)
    final = daemon.image("final", tags=[TAG], labels=PROOF)
    await window.close(daemon)
    stranger = daemon.image("stranger")

    def move_tag():
        daemon.images[final]["tags"].remove(TAG)
        daemon.images[stranger]["tags"].append(TAG)

    daemon.before_removal = move_tag
    custody = _custody(final)
    with pytest.raises(RuntimeError, match="reached beyond the run"):
        await _retire(daemon, custody, window)
    assert custody["image_removal"]["removed"] == [stranger]
    assert custody["owned_images_left"] == [final]


@pytest.mark.asyncio
async def test_a_build_that_never_started_prunes_nothing():
    """No build window proves no parent; a labelled image found by tag keeps its parents."""
    daemon = Daemon()
    parent = daemon.image("parent")
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=parent)
    custody = _custody()

    assert await _retire(daemon, custody, None) is False
    assert parent in daemon.images and final not in daemon.images
    assert custody["unproven_parents"] == [parent]


class IgnoresNoPrune(Daemon):
    """A daemon that prunes parents even when told --no-prune."""

    def _remove_untagged_chain(self, image_id, *, prune):
        return super()._remove_untagged_chain(image_id, prune=True)


@pytest.mark.asyncio
async def test_a_pruned_unproven_parent_is_caught_even_if_no_prune_is_ignored():
    """Measured: --no-prune keeps parents. The removal check does not rely on it."""
    daemon = IgnoresNoPrune()
    cached = daemon.image("cached-step")
    window = await BuildWindow.open(daemon)
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=cached)
    await window.close(daemon)
    custody = _custody(final)

    with pytest.raises(RuntimeError, match="reached beyond the run"):
        await _retire(daemon, custody, window)
    assert custody["image_removal"]["removed"] == sorted([final, cached])


CLASSIC_STATUS = [["Backing Filesystem", "extfs"], ["Supports d_type", "true"]]
CLASSIC = {"driver": "overlay2", "driver_type": None}


def _classic(daemon):
    daemon.driver, daemon.driver_status = CLASSIC["driver"], CLASSIC_STATUS
    daemon.reported_layers = [fake_id("layer-one"), fake_id("layer-two")]
    return daemon


@pytest.mark.asyncio
async def test_the_image_store_is_read_as_docker_info_reports_it():
    assert await image_store(Daemon()) == {"driver": "overlayfs", "driver_type": "io.containerd.snapshotter.v1"}
    assert await image_store(_classic(Daemon())) == CLASSIC


@pytest.mark.asyncio
async def test_the_image_store_keeps_no_host_storage_detail():
    """Review P3: DriverStatus can name host pools and datasets; only the store's identity is kept."""
    daemon = Daemon()
    daemon.driver, daemon.driver_status = "zfs", [["Zpool", "host-pool"], ["Parent Dataset", "host-pool/docker"]]
    assert await image_store(daemon) == {"driver": "zfs", "driver_type": None}


@pytest.mark.asyncio
async def test_a_driver_with_no_status_is_a_store_without_a_snapshotter():
    """Review P3: the vfs driver reports ``DriverStatus: null``."""
    daemon = Daemon()
    daemon.driver, daemon.driver_status = "vfs", None
    assert await image_store(daemon) == {"driver": "vfs", "driver_type": None}


@pytest.mark.asyncio
async def test_a_correct_removal_on_the_classic_store_is_confirmed():
    """Measured 12-27: the classic store prints freed layers as ``Deleted:`` beside the images (rv-4674-1)."""
    daemon = _classic(Daemon())
    base = daemon.image("base", tags=["alpine:3.19"])
    window = await BuildWindow.open(daemon)
    step = daemon.image("step", parent=base)
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=step)
    await window.close(daemon)
    custody = _custody(final)

    assert await _retire(daemon, custody, window) is True
    assert set(daemon.images) == {base}
    assert custody["cleanup_refusals"] == []
    assert custody["image_removal"]["reported_deleted"] == [final, step, *daemon.reported_layers]
    assert custody["image_removal"]["removed"] == sorted([final, step])


@pytest.mark.asyncio
async def test_what_was_removed_is_read_from_the_image_list_not_the_printed_lines():
    """A removal that printed no ``Deleted:`` line at all is still checked, and confirmed, by the list."""
    class Silent(Daemon):
        def _remove_untagged_chain(self, image_id, *, prune):
            super()._remove_untagged_chain(image_id, prune=prune)
            return []

    daemon = Silent()
    window = await BuildWindow.open(daemon)
    step = daemon.image("step")
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=step)
    await window.close(daemon)
    custody = _custody(final)

    assert await _retire(daemon, custody, window) is True
    assert custody["image_removal"]["reported_deleted"] == []
    assert custody["image_removal"]["removed"] == sorted([final, step])


@pytest.mark.asyncio
async def test_a_proven_parent_the_removal_left_behind_is_refused():
    """Condition 3 of rv-4674-1: a proven image that did not disappear is a refusal, not a repair."""
    class KeepsParents(Daemon):
        def _remove_untagged_chain(self, image_id, *, prune):
            return super()._remove_untagged_chain(image_id, prune=False)

    daemon = KeepsParents()
    window = await BuildWindow.open(daemon)
    step = daemon.image("step")
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=step)
    await window.close(daemon)
    custody = _custody(final)

    with pytest.raises(RuntimeError, match=r"left images proven to be the run's: \['" + step):
        await _retire(daemon, custody, window)
    assert step in daemon.images
    assert not [command for command in daemon.commands if command[:2] == ["image", "rm"] and step in command]


@pytest.mark.asyncio
async def test_another_clients_deletion_between_the_listings_is_refused():
    """A known limit of rv-4674-1: it cannot be told from the removal's own, so it refuses."""
    daemon = Daemon()
    window = await BuildWindow.open(daemon)
    final = daemon.image("final", tags=[TAG], labels=PROOF)
    await window.close(daemon)
    bystander = daemon.image("bystander", tags=["other:1"])
    daemon.after_removal = lambda: daemon.images.pop(bystander)
    custody = _custody(final)

    with pytest.raises(RuntimeError, match="reached beyond the run"):
        await _retire(daemon, custody, window)
    assert custody["image_removal"]["removed"] == sorted([final, bystander])


@pytest.mark.asyncio
async def test_a_parent_deleted_during_cleanup_ends_the_parent_walk():
    """The final image's parent chain names an image that no longer exists."""
    daemon = Daemon()
    window = await BuildWindow.open(daemon)
    step = daemon.image("step", parent=fake_id("vanished"))
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=step)
    await window.close(daemon)
    custody = _custody(final)

    assert await _retire(daemon, custody, window) is True
    assert custody["prunable_parents"] == [step]
    assert daemon.images == {}


async def _retire_after(daemon, custody, *, primary_failed):
    return await retire_keeping_primary_failure(daemon, primary_failed=primary_failed, label=LABEL,
                                                identity=IDENTITY, tag=TAG, custody=custody, window=None,
                                                before_removal=_no_record, force_containers=True)


@pytest.mark.asyncio
async def test_a_cleanup_refusal_is_recorded_not_raised_while_a_failure_propagates():
    daemon = Daemon()
    final = daemon.image("final", tags=[TAG], labels=PROOF)
    foreign = daemon.image("foreign", tags=["other:1"])
    daemon.container("impostor", foreign, PROOF)
    custody = _custody(final)

    assert await _retire_after(daemon, custody, primary_failed=True) is False
    assert custody["cleanup_failure"]["type"] == "RuntimeError"
    assert custody["cleanup_failure"]["reason"].startswith("refusing cleanup")
    assert custody["cleanup_refusals"] == ["container " + "impostor".ljust(64, "c")[:12] + ": not proven this run's"]


@pytest.mark.asyncio
async def test_a_docker_error_in_cleanup_is_recorded_while_a_failure_propagates():
    daemon = FailsAfterRefusal()
    final = daemon.image("final", tags=[TAG], labels=PROOF)
    foreign = daemon.image("foreign", tags=["other:1"])
    daemon.container("impostor", foreign, PROOF)
    custody = _custody(final)

    assert await _retire_after(daemon, custody, primary_failed=True) is False
    assert custody["cleanup_failure"] == {"type": "TimeoutError", "reason": "boundary timeout"}


@pytest.mark.asyncio
async def test_a_cleanup_refusal_is_raised_when_nothing_else_failed():
    daemon = Daemon()
    final = daemon.image("final", tags=[TAG], labels=PROOF)
    foreign = daemon.image("foreign", tags=["other:1"])
    daemon.container("impostor", foreign, PROOF)
    custody = _custody(final)

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire_after(daemon, custody, primary_failed=False)
    assert "cleanup_failure" not in custody


async def _finish(daemon, custody, *, stop_host, window=None):
    from tests.integration.visual_product_run import finish_run

    records = []
    await finish_run(daemon, stop_host=stop_host, custody=custody, record=lambda: records.append(dict(custody)),
                     label=LABEL, identity=IDENTITY, tag=TAG, window=window)
    return records


async def _host_stops():
    return None


async def _host_interrupted():
    raise KeyboardInterrupt


def _refusing_daemon():
    daemon = Daemon()
    final = daemon.image("final", tags=[TAG], labels=PROOF)
    foreign = daemon.image("foreign", tags=["other:1"])
    daemon.container("impostor", foreign, PROOF)
    return daemon, _custody(final)


@pytest.mark.asyncio
async def test_an_interrupt_while_the_host_stops_is_not_replaced_by_a_cleanup_refusal():
    """The run's body succeeded; Ctrl-C arrives while the host shuts down."""
    daemon, custody = _refusing_daemon()

    with pytest.raises(KeyboardInterrupt):
        await _finish(daemon, custody, stop_host=_host_interrupted)
    assert custody["primary_failure"] == {"type": "KeyboardInterrupt", "reason": "", "during": "host shutdown"}
    assert custody["cleanup_failure"]["type"] == "RuntimeError"
    assert custody["physical_cleanup_confirmed"] is False


@pytest.mark.asyncio
async def test_a_host_shutdown_failure_after_a_failed_run_is_recorded_beside_it():
    daemon, custody = _refusing_daemon()
    custody["primary_failure"] = {"type": "AssertionError", "reason": "plan refused"}

    with pytest.raises(KeyboardInterrupt):
        await _finish(daemon, custody, stop_host=_host_interrupted)
    assert custody["primary_failure"] == {"type": "AssertionError", "reason": "plan refused"}
    assert custody["host_shutdown_failure"]["type"] == "KeyboardInterrupt"


async def _host_times_out():
    raise TimeoutError("serving did not stop")


@pytest.mark.asyncio
async def test_a_host_shutdown_error_after_a_failed_run_is_recorded_not_raised():
    """Raising it would replace the run's own failure, which is propagating."""
    daemon, custody = _refusing_daemon()
    custody["primary_failure"] = {"type": "AssertionError", "reason": "plan refused"}

    await _finish(daemon, custody, stop_host=_host_times_out)
    assert custody["primary_failure"] == {"type": "AssertionError", "reason": "plan refused"}
    assert custody["host_shutdown_failure"] == {"type": "TimeoutError", "reason": "serving did not stop",
                                                "during": "host shutdown"}
    assert custody["cleanup_failure"]["type"] == "RuntimeError"


@pytest.mark.asyncio
async def test_a_host_shutdown_error_after_a_clean_run_is_raised():
    daemon = Daemon()
    custody = _custody(daemon.image("final", tags=[TAG], labels=PROOF))

    with pytest.raises(TimeoutError):
        await _finish(daemon, custody, stop_host=_host_times_out)
    assert custody["primary_failure"]["type"] == "TimeoutError"


@pytest.mark.asyncio
async def test_a_failed_run_keeps_its_failure_when_cleanup_refuses():
    daemon, custody = _refusing_daemon()
    custody["primary_failure"] = {"type": "AssertionError", "reason": "plan refused"}

    records = await _finish(daemon, custody, stop_host=_host_stops)
    assert custody["cleanup_failure"]["type"] == "RuntimeError"
    assert custody["physical_cleanup_confirmed"] is False
    assert records[-1]["cleanup_failure"] == custody["cleanup_failure"]


@pytest.mark.asyncio
async def test_a_clean_run_raises_a_cleanup_refusal():
    daemon, custody = _refusing_daemon()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _finish(daemon, custody, stop_host=_host_stops)
    assert "cleanup_failure" not in custody


@pytest.mark.asyncio
async def test_a_clean_run_with_nothing_left_is_confirmed():
    daemon = Daemon()
    window = await BuildWindow.open(daemon)
    final = daemon.image("final", tags=[TAG], labels=PROOF)
    await window.close(daemon)
    custody = _custody(final)

    await _finish(daemon, custody, stop_host=_host_stops, window=window)
    assert custody["physical_cleanup_confirmed"] is True
    assert daemon.images == {}


@pytest.mark.asyncio
async def test_the_runner_records_the_image_store_before_it_builds(tmp_path, monkeypatch):
    """rv-4674-1: a classic-store daemon is not refused, and the evidence names its store."""
    from kestrel_sovereign.visual_computer import docker as docker_module
    from tests.integration.visual_product_run import (
        InferenceUnderTest,
        run_visual_product,
    )

    class StopsAtBuild(Daemon):
        async def invoke(self, arguments, **options):
            if arguments[0] == "build":
                self.commands.append(list(arguments))
                raise RuntimeError("the test stops the run at its build")
            return await super().invoke(arguments, **options)

    daemon = _classic(StopsAtBuild())
    monkeypatch.setattr(docker_module, "DockerBoundary", lambda socket: daemon)
    custody = {"image_id": None, "session_id": None}
    recorded = []

    with pytest.raises(RuntimeError, match="stops the run at its build"):
        await run_visual_product(tmp_path, monkeypatch, inference=InferenceUnderTest(visual_model="m", llm_config={}),
                                 key="k", docker_socket="/unused", output=tmp_path, identity=IDENTITY,
                                 custody=custody, record=lambda: recorded.append(dict(custody)))
    assert custody["image_store"] == CLASSIC
    store_recorded = next(i for i, snapshot in enumerate(recorded) if "image_store" in snapshot)
    build_started = next(i for i, snapshot in enumerate(recorded) if snapshot.get("build") == "started")
    assert store_recorded < build_started
    assert [command[0] for command in daemon.commands].index("info") < \
        [command[0] for command in daemon.commands].index("build")


BASE_DIGEST = "mcr.microsoft.com/playwright/python@sha256:" + "7" * 64


@pytest.mark.asyncio
async def test_a_base_pulled_by_digest_during_the_build_is_kept_out_of_the_runs_images():
    """Review P1: the classic store keeps a base pulled by digest with no tag, only a digest.

    Docker's prune stops at it, so it must stop the parent walk too, and it is
    an input that arrived, not an orphan of the build.
    """
    daemon = Daemon()
    window = await BuildWindow.open(daemon)
    base = daemon.image("base", digests=[BASE_DIGEST])
    step = daemon.image("step", parent=base)
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=step)
    await window.close(daemon)
    custody = _custody(final)

    assert await _retire(daemon, custody, window) is True
    assert set(daemon.images) == {base}
    assert custody["prunable_parents"] == [step] and custody["unproven_parents"] == []
    assert custody["build_orphan_candidates"] == {}
    assert custody["referenced_images_arrived_during_build"] == {base: [BASE_DIGEST]}


@pytest.mark.asyncio
async def test_a_base_pulled_by_digest_before_the_build_ends_the_parent_walk():
    daemon = Daemon()
    base = daemon.image("base", digests=[BASE_DIGEST])
    window = await BuildWindow.open(daemon)
    step = daemon.image("step", parent=base)
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=step)
    await window.close(daemon)
    custody = _custody(final)

    assert await _retire(daemon, custody, window) is True
    assert set(daemon.images) == {base}
    assert custody["prunable_parents"] == [step]


def _built_with_a_worker():
    """A completed build whose image a container of the run still uses."""
    daemon = Daemon()
    base = daemon.image("base", tags=["alpine:3.19"])
    window = BuildWindow(frozenset(daemon.images))
    step = daemon.image("step", parent=base)
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=step)
    window.after = frozenset(daemon.images)
    daemon.container("worker", final, {**PROOF, LABEL: "lease"})
    return daemon, window, step, final


@pytest.mark.asyncio
async def test_custody_names_each_removal_before_it_happens():
    """A removal cannot be undone: the caller writes custody down before each one."""
    daemon, window, step, final = _built_with_a_worker()
    custody = _custody()
    seen = []

    def before_removal(resource):
        removals = [command for command in daemon.commands
                    if command[:2] in (["container", "rm"], ["image", "rm"])]
        seen.append((resource, copy.deepcopy(custody), removals))

    assert await _retire(daemon, custody, window, before_removal=before_removal) is True
    (container, at_container, done_then), (image, at_image, done_after) = seen
    assert (container, image) == ("container", "image")
    assert at_container["forced_cleanup_containers"] == ["worker".ljust(64, "c")] and done_then == []
    assert at_image["image_id"] == final and at_image["prunable_parents"] == [step]
    assert at_image["unproven_parents"] == []
    assert done_after == [["container", "rm", "--force", "worker".ljust(64, "c")]]


@pytest.mark.asyncio
async def test_a_container_carrying_the_label_after_the_removals_leaves_cleanup_unconfirmed():
    """A container that appears after the scan, carrying the run's label, is recorded as left.

    Every removal succeeds and every image is accounted for, so only the final
    listing of containers stands between this run and a confirmed cleanup.
    """
    daemon, window, step, _final = _built_with_a_worker()
    base = daemon.images[step]["parent"]
    daemon.after_removal = lambda: daemon.container("late", base, PROOF)
    custody = _custody()

    assert await _retire(daemon, custody, window) is False
    assert custody["owned_containers_left"] == ["late".ljust(64, "c")]
    assert custody["owned_images_left"] == [] and custody["build_orphan_candidates"] == {}
    assert custody["unproven_parents"] == [] and custody["build_end_observed"] is True


@pytest.mark.parametrize("refused", ["container", "image"])
@pytest.mark.asyncio
async def test_a_removal_custody_cannot_name_is_not_made(refused):
    daemon, window, step, final = _built_with_a_worker()
    custody = _custody()
    refusal = OSError("custody write refused")

    def before_removal(resource):
        if resource == refused:
            raise refusal

    with pytest.raises(OSError) as raised:
        await _retire(daemon, custody, window, before_removal=before_removal)
    assert raised.value is refusal
    assert {final, step} <= set(daemon.images)
    assert not any(command[:2] == ["image", "rm"] for command in daemon.commands)
    assert bool(daemon.containers) is (refused == "container")


@pytest.mark.asyncio
async def test_the_fixture_writes_custody_before_each_removal():
    """``finish_run`` hands the helper its ``record``, so custody names each removal before it is made."""
    from tests.integration.visual_product_run import finish_run

    daemon, window, _step, final = _built_with_a_worker()
    custody = _custody()
    writes = []

    def record():
        removals = [command for command in daemon.commands
                    if command[:2] in (["container", "rm"], ["image", "rm"])]
        writes.append((list(custody["forced_cleanup_containers"]), custody["image_id"], len(removals)))

    with pytest.raises(AssertionError, match="forced cleanup"):
        await finish_run(daemon, stop_host=_host_stops, custody=custody, record=record,
                         label=LABEL, identity=IDENTITY, tag=TAG, window=window)
    worker = "worker".ljust(64, "c")
    assert writes[:2] == [([worker], None, 0), ([worker], final, 1)]
    assert not daemon.containers and set(daemon.images) == {fake_id("base")}


@pytest.mark.asyncio
async def test_a_run_that_forces_no_containers_leaves_one_on_its_image_and_the_image():
    """Review P2: the label a container copies from the image proves nothing about who made it."""
    daemon, window, step, final = _built_with_a_worker()
    custody = _custody()

    with pytest.raises(RuntimeError, match="still on an image carrying the run's label; not forced"):
        await _retire(daemon, custody, window, force_containers=False)
    assert "worker".ljust(64, "c") in daemon.containers and {final, step} <= set(daemon.images)
    assert not any(command[:2] in (["container", "rm"], ["image", "rm"]) for command in daemon.commands)
    assert custody["forced_cleanup_containers"] == []
    assert custody["owned_containers_left"] == ["worker".ljust(64, "c")]


def _built():
    """A completed build of the run's image on a tagged base, with no container left on it."""
    daemon = Daemon()
    base = daemon.image("base", tags=["alpine:3.19"])
    window = BuildWindow(frozenset(daemon.images))
    step = daemon.image("step", parent=base)
    final = daemon.image("final", tags=[TAG], labels=PROOF, parent=step)
    daemon.emit("tag", final, TAG)  # The build's own event, before the window: the buffer reaches back past it.
    window.after = frozenset(daemon.images)
    return daemon, window, step, final


def _move_tag(daemon, source, target):
    """Another client moves the run's tag between the inspection and the removal.

    Measured (#4770): the move emits a ``tag`` event for the image that receives the tag, and no ``untag``.
    """
    daemon.images[source]["tags"].remove(TAG)
    daemon.images[target]["tags"].append(TAG)
    daemon.emit("tag", target, TAG)


STORES = pytest.mark.parametrize("store", ["containerd", "classic"])


def _on(daemon, store):
    """The scripted daemon reporting ``store``: the untag event's name follows it (measured, #4770)."""
    if store == "classic":
        daemon.driver, daemon.driver_status = "overlay2", [["Backing Filesystem", "extfs"]]
    return daemon


def _observed(final):
    return f"the run's tag is gone, its image {final} is still present, and nothing was deleted"


def _unsettled(final, why, *, keeping=None):
    """The refusal when the events do not settle which image lost the tag (rv-4770-1, condition 4)."""
    moved = f"the tag having moved to another image, which lost it; the run could not name that image: {why} (#4770)"
    if keeping:
        return f"{_observed(final)}: {keeping}; also possible: {moved}"
    return f"{_observed(final)}: consistent with {moved}"


def _still_named(final, keeping=None):
    said = "the daemon's untag event shows the tag still named it when removed, and the daemon kept it"
    return f"{_observed(final)}: {said}" + (f"; {keeping}" if keeping else "")


def _moved(final, other):
    return f"{_observed(final)}: the daemon's untag event shows the tag had moved to image {other}, which lost it (#4770)"


@pytest.mark.asyncio
@STORES
async def test_a_tag_moved_to_an_image_that_keeps_another_tag_is_named_by_its_untag_event(store):
    """rv-4770-1: nothing is deleted and the run's image stays; the removal's untag event names the image
    that lost the tag, by the tag on containerd and by its own ID on classic, and the move is stated."""
    daemon, window, step, final = _built()
    _on(daemon, store)
    other = daemon.image("other", tags=["other:keep"])
    daemon.before_removal = lambda: _move_tag(daemon, final, other)
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"] == [
        f"the removal left images proven to be the run's: {sorted([final, step])}",
        _moved(final, other),
    ]
    removal = custody["image_removal"]
    assert removal["removed"] == [] and removal["untagged"] == [TAG]
    assert {key: removal["kept"][key] for key in ("references", "children")} == {"references": [], "children": []}
    events = removal["kept"]["events"]
    assert events["since"] == removal["events_since"] and events["attributed"] == other
    assert events["untag"] == [{"id": other, "name": TAG if store == "containerd" else other}]
    assert "unsettled" not in events
    assert custody["owned_images_left"] == [final]
    assert daemon.images[other]["tags"] == ["other:keep"]  # Nothing is repaired: the tag is not put back.


@pytest.mark.asyncio
async def test_a_tag_moved_before_the_first_listing_is_named_by_the_removal_s_untag_event():
    """#4759: the move need not fall between the two listings. Moved from the
    run's own ``before_removal``, after the ownership inspection and before
    the removal's first listing of every image, it is refused alike. What
    ``image rm`` printed is the tag alone (as measured on both stores, #4670,
    and modelled by the fake); the image that lost the tag is named only by
    the daemon's untag event (#4770)."""
    daemon, window, _step, final = _built()
    other = daemon.image("other", tags=["other:keep"])
    custody = _custody()
    moved_at = []

    def before_removal(resource):
        if resource == "image":
            moved_at.append(len(daemon.commands))
            _move_tag(daemon, final, other)

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window, before_removal=before_removal)
    removal = daemon.commands.index(["image", "rm", TAG])
    unfiltered = [index for index, command in enumerate(daemon.commands[:removal])
                  if command[:2] == ["image", "ls"] and "--filter" not in command]
    assert len(moved_at) == 1 and unfiltered and min(unfiltered) >= moved_at[0]
    assert custody["cleanup_refusals"][-1] == _moved(final, other)
    assert custody["image_removal"]["untagged"] == [TAG]
    assert custody["image_removal"]["kept"]["events"]["attributed"] == other


@pytest.mark.asyncio
async def test_a_tag_moved_to_an_image_with_no_other_tag_is_caught_by_the_list_check_alone():
    daemon, window, step, final = _built()
    other = daemon.image("other")
    daemon.before_removal = lambda: _move_tag(daemon, final, other)
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"] == [
        f"the removal reached beyond the run: removed {[other]}",
        f"the removal left images proven to be the run's: {sorted([final, step])}",
    ]
    assert "kept" not in custody["image_removal"]
    assert not any(command[0] == "events" for command in daemon.commands)


@pytest.mark.asyncio
@STORES
async def test_a_run_image_kept_for_another_reference_is_not_reported_as_moved(store):
    """rv-4770-1: the untag event names the run's own image, so the tag had not moved; the reference is named."""
    daemon, window, _step, final = _built()
    _on(daemon, store)
    daemon.before_removal = lambda: daemon.images[final]["tags"].append("other:ref")
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"][-1] == _still_named(final, "it has other references ['other:ref'], which can keep it")
    kept = custody["image_removal"]["kept"]
    assert (kept["references"], kept["children"], kept["events"]["attributed"]) == (["other:ref"], [], final)


@pytest.mark.asyncio
@STORES
async def test_a_run_image_kept_for_an_image_built_from_it_is_not_reported_as_moved(store):
    """Measured on the classic store: removing the tag of an image with a child untags it and deletes nothing."""
    daemon, window, _step, final = _built()
    _on(daemon, store)
    child = daemon.image("child", tags=["child:1"], labels=PROOF, parent=final)
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"][-1] == _still_named(final, f"it has images built from it {[child]}, which can keep it")
    kept = custody["image_removal"]["kept"]
    assert (kept["references"], kept["children"], kept["events"]["attributed"]) == ([], [child], final)
    assert custody["owned_images_left"] == sorted([final, child])


@pytest.mark.asyncio
async def test_a_correct_removal_reports_no_kept_image():
    daemon, window, step, final = _built()
    custody = _custody()

    assert await _retire(daemon, custody, window) is True
    assert custody["cleanup_refusals"] == []
    assert custody["image_removal"]["removed"] == sorted([final, step])
    assert "kept" not in custody["image_removal"]
    assert not any(command[0] == "events" for command in daemon.commands)


@pytest.mark.asyncio
async def test_a_run_image_kept_for_both_causes_names_both():
    daemon, window, _step, final = _built()
    child = daemon.image("child", tags=["child:1"], labels=PROOF, parent=final)
    daemon.before_removal = lambda: daemon.images[final]["tags"].append("other:ref")
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"][-1] == _still_named(
        final, f"it has other references ['other:ref'] and images built from it {[child]}, which can keep it")


@pytest.mark.asyncio
async def test_another_clients_untag_in_the_window_leaves_the_move_unsettled_on_the_classic_store():
    """rv-4770-1 condition 3: two untag events named by image ID, so neither is the run's; both are listed."""
    daemon, window, step, final = _built()
    _on(daemon, "classic")
    other = daemon.image("other", tags=["other:keep"])
    theirs = daemon.image("theirs", tags=["theirs:a", "theirs:b"])

    def another_client():
        _move_tag(daemon, final, other)
        daemon.images[theirs]["tags"].remove("theirs:b")
        daemon.emit("untag", theirs, theirs)

    daemon.before_removal = another_client
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    why = ("no untag event named the run's tag, and 2 fell in the window, so none was the only one;"
           f" candidates {sorted([other, theirs])}")
    assert custody["cleanup_refusals"] == [
        f"the removal left images proven to be the run's: {sorted([final, step])}",
        _unsettled(final, why),
    ]
    events = custody["image_removal"]["kept"]["events"]
    assert events["attributed"] is None
    assert events["unsettled"] == "no untag event named the run's tag, and 2 fell in the window, so none was the only one"


@pytest.mark.asyncio
async def test_another_clients_untag_in_the_window_is_told_apart_by_name_on_the_containerd_store():
    """The same window on containerd: the other client's untag names its own tag, so the run's is found."""
    daemon, window, _step, final = _built()
    other = daemon.image("other", tags=["other:keep"])
    theirs = daemon.image("theirs", tags=["theirs:a", "theirs:b"])

    def another_client():
        _move_tag(daemon, final, other)
        daemon.images[theirs]["tags"].remove("theirs:b")
        daemon.emit("untag", theirs, "theirs:b")

    daemon.before_removal = another_client
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"][-1] == _moved(final, other)


@pytest.mark.asyncio
async def test_an_untag_named_by_its_image_is_not_the_only_one_beside_an_untag_named_by_another_reference():
    """rv-4770-1 condition 3: an untag named by its image ID is the run's only when no other untag fell in the
    window, whatever names the others. The run's untag is named by ID (classic); another client's by its tag."""
    daemon, window, step, final = _built()
    _on(daemon, "classic")
    other = daemon.image("other", tags=["other:keep"])
    theirs = daemon.image("theirs", tags=["theirs:a", "theirs:b"])

    def another_client():
        _move_tag(daemon, final, other)
        daemon.images[theirs]["tags"].remove("theirs:b")
        daemon.emit("untag", theirs, "theirs:b")

    daemon.before_removal = another_client
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    why = "no untag event named the run's tag, and 2 fell in the window, so none was the only one"
    assert custody["cleanup_refusals"] == [
        f"the removal left images proven to be the run's: {sorted([final, step])}",
        _unsettled(final, f"{why}; candidates {[other]}"),
    ]
    assert custody["image_removal"]["kept"]["events"]["attributed"] is None


@pytest.mark.asyncio
@STORES
async def test_a_moved_tag_is_reported_alone_and_the_image_s_other_references_are_recorded(store):
    """When the event shows the tag moved, the refusal names the image that lost it; what can keep the run's
    image is recorded, not said, because the move, not a reference, is why the removal left it."""
    daemon, window, _step, final = _built()
    _on(daemon, store)
    daemon.images[final]["tags"].append("extra:keep")
    other = daemon.image("other", tags=["other:keep"])
    daemon.before_removal = lambda: _move_tag(daemon, final, other)
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"][-1] == _moved(final, other)
    assert custody["image_removal"]["kept"]["references"] == ["extra:keep"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("tick_ns", "zone"), [
    # One nanosecond to a second a tick: the start, ticks 14 in, prints 9 fraction digits down to none.
    *((10**exponent, UTC) for exponent in range(10)),
    (10**7, timezone(timedelta(hours=-7))),
    (10**7, timezone(timedelta(hours=5, minutes=30))),
], ids=[*(f"{9 - exponent}-digit-fraction" for exponent in range(10)), "offset-west", "offset-east-half-hour"])
async def test_the_window_starts_where_the_daemon_s_clock_says_in_every_shape_it_prints(tick_ns, zone):
    """#4777: Docker prints ``SystemTime`` as Go does, dropping a fraction's trailing zeros (``.07``), the
    point with them when none is left, and printing the daemon's zone. Another client's untag from just
    before the window must stay out of it: inside, on the classic store, it would leave the run's untag not
    the only one, and the move unsettled."""
    daemon, window, _step, final = _built()
    _on(daemon, "classic")
    daemon.tick_ns, daemon.zone = tick_ns, zone
    other = daemon.image("other", tags=["other:keep"])
    theirs = daemon.image("theirs", tags=["theirs:a", "theirs:b"])
    daemon.images[theirs]["tags"].remove("theirs:b")
    daemon.clock += 10  # The daemon has run a while, so a start misread as earlier would reach back past this:
    daemon.emit("untag", theirs, theirs)  # a few ticks before the run reads the window's start.
    daemon.before_removal = lambda: _move_tag(daemon, final, other)
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"][-1] == _moved(final, other)
    assert custody["image_removal"]["kept"]["events"]["untag"] == [{"id": other, "name": other}]


@pytest.mark.asyncio
@pytest.mark.parametrize("printed", [
    b"2026-12-28T00:00:00Z and more\n",
    b"2026-12-28T00:00:00.1234567890Z\n",
    b"2026-12-28T00:00:00.Z\n",
    b"2026-12-28T00:00:00.5\n",
    b"2026-12-28T00:00:00+0700\n",
    b"2026-12-28T00:00Z\n",
    b"2026-13-28T00:00:00Z\n",
], ids=["trailing-text", "ten-digit-fraction", "empty-fraction", "no-zone", "offset-without-colon", "no-seconds",
        "no-such-month"])
async def test_a_clock_that_prints_a_malformed_time_is_unread_and_changes_nothing(printed):
    """#4777: each part of the time is checked; one the daemon could not have printed bounds no window."""
    daemon, window, step, final = _built()
    daemon.clock_output = printed
    custody = _custody()

    assert await _retire(daemon, custody, window) is True
    assert custody["cleanup_refusals"] == [] and custody["image_removal"]["removed"] == sorted([final, step])
    assert custody["image_removal"]["events_since"]["unread"].startswith("the daemon's clock could not be read (ValueError(")


@pytest.mark.asyncio
async def test_two_untag_events_naming_the_run_s_tag_leave_the_move_unsettled():
    daemon, window, _step, final = _built()
    other = daemon.image("other", tags=["other:keep"])
    earlier = daemon.image("earlier", tags=["earlier:keep"])

    def another_client():
        daemon.emit("untag", earlier, TAG)  # It tagged and untagged its own image with the run's tag.
        _move_tag(daemon, final, other)

    daemon.before_removal = another_client
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"][-1] == _unsettled(
        final, f"untag events naming the run's tag name more than one image; candidates {sorted([earlier, other])}")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    ResourceOutcomeUnknown("docker_transport_outcome_unknown"), OSError(11, "Resource temporarily unavailable"),
    b"not json\n", b'"an event"\n', b'{"Type": "image", "Action": "tag"}\n',
    b'{"Type": "image", "Action": "untag", "timeNano": 1}\n',
    b'{"Type": "image", "Action": "untag", "timeNano": 1, "Actor": {"Attributes": {"name": "t"}}}\n',
], ids=["unreadable", "not-launched", "not-json", "not-an-object", "no-time", "untag-without-actor",
        "untag-without-id"])
async def test_events_that_cannot_be_read_keep_today_s_possible_wording_and_the_same_outcome(failure):
    """rv-4770-1 conditions 1 and 7: a failed or malformed read settles nothing and changes nothing else."""
    daemon, window, step, final = _built()
    other = daemon.image("other", tags=["other:keep"])
    daemon.before_removal = lambda: _move_tag(daemon, final, other)
    if isinstance(failure, bytes):
        daemon.events_output = failure
    else:
        daemon.events_failure = failure
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    refusals = custody["cleanup_refusals"]
    assert refusals[0] == f"the removal left images proven to be the run's: {sorted([final, step])}"
    assert len(refusals) == 2
    assert refusals[1].startswith(f"{_observed(final)}: consistent with the tag having moved to another image,"
                                  " which lost it; the run could not name that image: the daemon's events could not be read (")
    assert custody["image_removal"]["kept"]["events"]["unsettled"].startswith("the daemon's events could not be read (")
    assert custody["owned_images_left"] == [final]


def _fail_the_clock(daemon, failure):
    """Make the daemon's clock fail with ``failure``, or print it when it is bytes; returns the error the run sees."""
    if isinstance(failure, bytes):
        daemon.clock_output = failure
        return ValueError(f"not a daemon time: {failure.decode().strip()!r}")
    daemon.clock_failure = failure
    return failure


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [ResourceOutcomeUnknown("docker_transport_outcome_unknown"),
                                     OSError(11, "Resource temporarily unavailable"), b"yesterday\n"],
                         ids=["unknown", "not-launched", "not-a-time"])
async def test_a_clock_that_cannot_be_read_before_a_correct_removal_changes_nothing(failure):
    """rv-4770-1 condition 1: the one read added to the passing path cannot change its outcome."""
    daemon, window, step, final = _built()
    failure = _fail_the_clock(daemon, failure)
    custody = _custody()

    assert await _retire(daemon, custody, window) is True
    assert custody["cleanup_refusals"] == [] and custody["image_removal"]["removed"] == sorted([final, step])
    assert custody["image_removal"]["events_since"] == {"unread": f"the daemon's clock could not be read ({failure!r})"}


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [ResourceOutcomeUnknown("docker_transport_outcome_unknown"), b"yesterday\n"],
                         ids=["unknown", "not-a-time"])
async def test_a_clock_that_cannot_be_read_before_the_removal_leaves_the_move_unsettled(failure):
    daemon, window, _step, final = _built()
    other = daemon.image("other", tags=["other:keep"])
    daemon.before_removal = lambda: _move_tag(daemon, final, other)
    failure = _fail_the_clock(daemon, failure)
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"][-1] == _unsettled(
        final, f"the window's start was not read before the removal: the daemon's clock could not be read ({failure!r})")
    assert not any(command[0] == "events" for command in daemon.commands)


@pytest.mark.asyncio
async def test_a_clock_that_cannot_be_read_after_the_removal_leaves_the_move_unsettled():
    daemon, window, _step, final = _built()
    other = daemon.image("other", tags=["other:keep"])
    daemon.before_removal = lambda: _move_tag(daemon, final, other)
    failure = ResourceOutcomeUnknown("docker_transport_outcome_unknown")

    def fail_the_clock():
        daemon.clock_failure = failure

    daemon.after_removal = fail_the_clock
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"][-1] == _unsettled(
        final, f"the window's end was not read: the daemon's clock could not be read ({failure!r})")
    assert not any(command[0] == "events" for command in daemon.commands)


def _incomplete(held):
    return (f"none of the {held} events the daemon still held up to the window's end is from before its start,"
            " so the window's oldest may be lost")


@pytest.mark.asyncio
async def test_a_window_that_fills_the_event_buffer_leaves_the_move_unsettled():
    """Measured: the daemon keeps 256 events; once none from before the window remain, its oldest may be lost."""
    daemon, window, _step, final = _built()
    other = daemon.image("other", tags=["other:keep"])

    def busy_client():
        for index in range(daemon.event_buffer + 44):
            daemon.emit("tag", other, f"busy:{index}")
        _move_tag(daemon, final, other)

    daemon.before_removal = busy_client
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"][-1] == _unsettled(final, _incomplete(daemon.event_buffer))


@pytest.mark.asyncio
async def test_events_after_the_window_that_push_the_run_s_untag_out_leave_the_move_unsettled():
    """Review P2, measured on both stores: events after ``until`` still take the oldest places in the
    buffer, so a window can lose the run's untag while returning far fewer than 256 events. Here what
    is left of the window is another client's lone untag, by image ID, which would be the "sole" one."""
    daemon, window, _step, final = _built()
    _on(daemon, "classic")
    other = daemon.image("other", tags=["other:keep"])
    theirs = daemon.image("theirs", tags=["theirs:a", "theirs:b"])
    daemon.before_removal = lambda: _move_tag(daemon, final, other)
    daemon.after_removal = lambda: daemon.emit("untag", theirs, theirs)  # Inside the window, after the run's.
    answer = daemon.invoke

    def the_run_s_untag():
        return [event for event in daemon.events if event["Action"] == "untag" and event["Actor"]["ID"] == other]

    async def invoke(arguments, **options):
        if arguments[0] == "events":
            daemon.clock += 1  # Strictly after the window's end, before the read.
            while the_run_s_untag():
                daemon.emit("tag", other, "later")
        return await answer(arguments, **options)

    daemon.invoke = invoke
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    events = custody["image_removal"]["kept"]["events"]
    assert events["untag"] == [{"id": theirs, "name": theirs}]  # All the window still held of untags.
    assert events["attributed"] is None
    assert daemon.commands.count(["events", "--since", "0", "--until", events["until"], "--format", "{{json .}}"]) == 1
    assert custody["cleanup_refusals"][-1] == _unsettled(final, _incomplete(1))


@pytest.mark.asyncio
async def test_an_untag_from_before_the_window_is_not_counted_in_it():
    """The read takes every event the daemon holds; only those from the window's start count. On the
    classic store an older ID-named untag would otherwise leave the run's untag not the only one."""
    daemon, window, _step, final = _built()
    _on(daemon, "classic")
    other = daemon.image("other", tags=["other:keep"])
    earlier = daemon.image("earlier", tags=["earlier:a"])
    daemon.emit("untag", earlier, earlier)  # Another client's, before the run's clock read.
    daemon.before_removal = lambda: _move_tag(daemon, final, other)
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"][-1] == _moved(final, other)
    assert custody["image_removal"]["kept"]["events"]["untag"] == [{"id": other, "name": other}]


@pytest.mark.asyncio
@pytest.mark.parametrize("theirs_untag", [False, True], ids=["no-untag", "only-theirs"])
async def test_a_window_without_the_run_s_untag_attributes_nothing(theirs_untag):
    """rv-4770-1 condition 3, otherwise: with no untag at all, or only one naming another reference, none
    is the run's. (The run's own is dropped here as a daemon that failed to record it would.)"""
    daemon, window, _step, final = _built()
    other = daemon.image("other", tags=["other:keep"])
    theirs = daemon.image("theirs", tags=["theirs:a"])

    def another_client():
        _move_tag(daemon, final, other)
        if theirs_untag:
            daemon.emit("untag", theirs, "theirs:b")

    daemon.before_removal = another_client

    def drop_the_run_s_untag():
        daemon.events = [event for event in daemon.events if event["Actor"]["ID"] != other]

    daemon.after_removal = drop_the_run_s_untag
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    why = ("no untag event in the window named the run's tag or an image" if theirs_untag
           else "no untag event fell in the window")
    assert custody["cleanup_refusals"][-1] == _unsettled(final, why)
    assert custody["image_removal"]["kept"]["events"]["attributed"] is None


@pytest.mark.asyncio
async def test_an_untag_naming_an_image_gone_from_the_listing_leaves_the_move_unsettled():
    """rv-4770-1 condition 4: the move is stated only for an image still listed after the removal."""
    daemon, window, _step, final = _built()
    other = daemon.image("other", tags=["other:keep"])
    daemon.before_removal = lambda: _move_tag(daemon, final, other)
    removed = []
    daemon.after_removal = lambda: removed.append(True)
    answer = daemon.invoke

    async def invoke(arguments, **options):
        if removed and arguments == ["image", "inspect", TAG] and other in daemon.images:
            daemon.images.pop(other)  # Another client deletes it after the removal's own listings.
        return await answer(arguments, **options)

    daemon.invoke = invoke
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"][-1] == _unsettled(
        final, f"the untag event names {other}, which is not listed after the removal; candidates {[other]}")
    assert custody["image_removal"]["kept"]["events"]["attributed"] is None


@pytest.mark.asyncio
async def test_a_tag_back_on_the_run_image_after_the_removal_is_not_reported_as_gone():
    """Another client tags the run's image again as the removal returns: the tag is not gone, so no cause is claimed."""
    daemon, window, step, final = _built()
    daemon.before_removal = lambda: daemon.images[final]["tags"].append("other:ref")
    daemon.after_removal = lambda: daemon.images[final]["tags"].append(TAG)
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"] == [f"the removal left images proven to be the run's: {sorted([final, step])}"]
    assert "kept" not in custody["image_removal"]


@pytest.mark.asyncio
async def test_a_timeout_while_explaining_a_kept_image_keeps_the_record_of_what_was_left():
    """Review P3: the explanation inspects every image, so it runs after what was left is recorded."""
    daemon, window, step, final = _built()
    other = daemon.image("other", tags=["other:keep"])
    daemon.before_removal = lambda: _move_tag(daemon, final, other)
    answer = daemon.invoke

    async def invoke(arguments, **options):
        if arguments == ["image", "inspect", other]:
            raise TimeoutError("inspect timed out")
        return await answer(arguments, **options)

    daemon.invoke = invoke
    custody = _custody()

    with pytest.raises(TimeoutError):
        await _retire(daemon, custody, window)
    assert custody["owned_images_left"] == [final] and custody["owned_containers_left"] == []
    assert custody["build_orphan_candidates"] == {step: "RUN step"} and custody["build_end_observed"] is True
    assert custody["cleanup_refusals"] == [f"the removal left images proven to be the run's: {sorted([final, step])}"]


@pytest.mark.asyncio
async def test_a_run_image_kept_for_a_digest_names_the_digest():
    """A digest in another repository is a reference too (measured on the classic store, rv-4674-1)."""
    daemon, window, _step, final = _built()
    digest = "registry.example/other@sha256:" + "d" * 64
    daemon.before_removal = lambda: daemon.images[final]["digests"].append(digest)
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    kept = custody["image_removal"]["kept"]
    assert (kept["references"], kept["children"]) == ([digest], [])
    assert custody["cleanup_refusals"][-1] == _still_named(final, f"it has other references {[digest]}, which can keep it")


@pytest.mark.asyncio
async def test_a_run_image_gone_before_it_is_explained_is_not_explained():
    """Another client deletes the run's image after the removal's last listing: nothing is claimed about it."""
    daemon, window, step, final = _built()
    other = daemon.image("other", tags=["other:keep"])
    daemon.before_removal = lambda: _move_tag(daemon, final, other)
    removed = []
    daemon.after_removal = lambda: removed.append(True)
    answer = daemon.invoke

    async def invoke(arguments, **options):
        if removed and arguments == ["image", "inspect", TAG] and final in daemon.images:
            daemon.images.pop(final)
        return await answer(arguments, **options)

    daemon.invoke = invoke
    custody = _custody()

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await _retire(daemon, custody, window)
    assert custody["cleanup_refusals"] == [f"the removal left images proven to be the run's: {sorted([final, step])}"]
    assert "kept" not in custody["image_removal"]
