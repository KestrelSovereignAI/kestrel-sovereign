"""Evidence/cleanup guard tests; only the opt-in daemon run proves isolation."""
import json

import pytest
from kestrel_sdk.resources import ResourceOutcomeUnknown

from kestrel_sovereign.visual_computer.docker import LABEL, DockerCommandError
from scripts import verify_visual_docker_adapters as verifier
from scripts.verify_visual_browser_sandbox import CONTEXT
from scripts.visual_build_custody import build_arguments
from tests.utils.visual_docker_daemon import Daemon, fake_id


@pytest.mark.asyncio
async def test_existing_evidence_is_not_reused(tmp_path):
    (tmp_path / "keep").write_text("keep")
    with pytest.raises(FileExistsError):
        await verifier.run(tmp_path, "/must-not-connect")
    assert (tmp_path / "keep").read_text() == "keep"


def _daemon(monkeypatch):
    """The scripted daemon the verifier's boundary talks to, on a pulled base image."""
    from kestrel_sovereign.visual_computer import docker

    daemon = Daemon()
    daemon.build_base = daemon.image("base", tags=["playwright:base"])
    monkeypatch.setattr(docker, "DockerBoundary", lambda socket: daemon)
    return daemon


async def _passes(boundary, image, identity, output):
    return {"scenario": "complete"}


def _custody(output):
    return json.loads((output / "custody.json").read_text())


@pytest.mark.asyncio
async def test_a_run_records_the_image_store_builds_in_a_window_and_retires_its_image(tmp_path, monkeypatch):
    """#4674 and rv-4674-1, on a classic-store daemon, which prints freed layers as ``Deleted:``."""
    daemon = _daemon(monkeypatch)
    daemon.driver, daemon.driver_status = "overlay2", [["Backing Filesystem", "extfs"]]
    daemon.reported_layers = [fake_id("layer")]
    output = tmp_path / "evidence"

    custody = await verifier.run(output, "/fixture.sock", scenario=_passes)

    assert custody["outcome"] == "passed" and custody["cleanup_confirmed"] is True
    assert custody["image_store"] == {"driver": "overlay2", "driver_status": [["Backing Filesystem", "extfs"]]}
    tag = "kestrel-visual-adapter-proof:" + custody["identity"]
    build = build_arguments(LABEL, custody["identity"], tag, CONTEXT)
    assert build[:3] == ["build", "--force-rm", "--no-cache"]
    commands = daemon.commands
    assert commands.index(["info", "--format", "{{json .}}"]) < commands.index(
        ["image", "ls", "-aq", "--no-trunc"]) < commands.index(build)
    assert (output / "images-before-build.txt").read_text() == fake_id("base") + "\n"
    assert set(daemon.images) == {fake_id("base")}
    assert custody["image_removal"]["removed"] == custody["image_removal"]["proven"] == sorted(
        [fake_id("built-final"), fake_id("built-step")])
    assert _custody(output)["custody_state"] == "final"


@pytest.mark.asyncio
async def test_a_failed_builds_committed_steps_are_recorded_and_never_removed(tmp_path, monkeypatch):
    """Measured: a failed legacy build leaves its committed steps, untagged, outside any tag."""
    daemon = _daemon(monkeypatch)
    daemon.build_failure = DockerCommandError("docker_command_failed", diagnostics=b"Step 3/8 : RUN false")
    output = tmp_path / "evidence"

    with pytest.raises(ExceptionGroup) as raised:
        await verifier.run(output, "/fixture.sock", scenario=_passes)

    assert raised.value.subgroup(DockerCommandError) is not None
    custody = _custody(output)
    assert custody["cleanup_confirmed"] is False and custody["outcome"] == "failed"
    assert custody["build_end_observed"] is False
    assert list(custody["build_orphan_candidates"]) == [fake_id("built-step")]
    assert fake_id("built-step") in daemon.images
    assert not [command for command in daemon.commands if command[:2] == ["image", "rm"]]
    assert (output / "build.log").read_bytes() == b"Step 3/8 : RUN false"


@pytest.mark.asyncio
async def test_an_unknown_build_does_not_claim_cleanup_even_with_nothing_left(tmp_path, monkeypatch):
    daemon = _daemon(monkeypatch)
    daemon.build_steps = []
    daemon.build_failure = ResourceOutcomeUnknown("build_unknown")
    output = tmp_path / "evidence"

    with pytest.raises(ExceptionGroup) as raised:
        await verifier.run(output, "/fixture.sock", scenario=_passes)

    assert raised.value.subgroup(ResourceOutcomeUnknown) is not None
    custody = _custody(output)
    assert custody["cleanup_confirmed"] is False
    assert custody["outcome_unknown"] is True
    assert set(daemon.images) == {fake_id("base")}


@pytest.mark.asyncio
async def test_a_container_left_on_the_image_is_forced_out_and_fails_cleanup(tmp_path, monkeypatch):
    """A container outliving its release is the run's (it carries the image's label) but a cleanup failure."""
    daemon = _daemon(monkeypatch)
    output = tmp_path / "evidence"

    async def leaves_a_container(boundary, image, identity, output):
        daemon.container("leftover", image["Id"], image["Config"]["Labels"])
        return {"scenario": "complete"}

    with pytest.raises(RuntimeError, match="needed forced cleanup"):
        await verifier.run(output, "/fixture.sock", scenario=leaves_a_container)

    custody = _custody(output)
    assert custody["forced_cleanup_containers"] == ["leftover".ljust(64, "c")]
    assert custody["cleanup_confirmed"] is False and custody["outcome"] == "failed"
    assert daemon.containers == {}
