"""Evidence/cleanup guard tests; only the opt-in daemon run proves isolation."""
import hashlib
import json

import pytest
from kestrel_sdk.resources import ResourceNotFound, ResourceOutcomeUnknown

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
    assert custody["image_store"] == {"driver": "overlay2", "driver_type": None}
    tag = "kestrel-visual-adapter-proof:" + custody["identity"]
    build = build_arguments(LABEL, custody["identity"], tag, CONTEXT)
    assert build[:3] == ["build", "--force-rm", "--no-cache"]
    commands = daemon.commands
    assert commands.index(["info", "--format", "{{json .}}"]) < commands.index(
        ["image", "ls", "-aq", "--no-trunc"]) < commands.index(build)
    assert (output / "images-before-build.private.txt").read_text() == fake_id("base") + "\n"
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
async def test_a_container_left_on_the_image_is_refused_and_both_are_left(tmp_path, monkeypatch):
    """A container outliving its release carries the run's label, copied from the image, but is never forced."""
    daemon = _daemon(monkeypatch)
    output = tmp_path / "evidence"
    leftover = "leftover".ljust(64, "c")

    async def leaves_a_container(boundary, image, identity, output):
        daemon.container("leftover", image["Id"], image["Config"]["Labels"])
        return {"scenario": "complete"}

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await verifier.run(output, "/fixture.sock", scenario=leaves_a_container)

    custody = _custody(output)
    assert custody["cleanup_refusals"] == [f"container {leftover[:12]}: still on an image carrying the run's label; not forced"]
    assert custody["owned_containers_left"] == [leftover]
    assert custody["cleanup_confirmed"] is False and custody["outcome"] == "failed"
    assert leftover in daemon.containers and fake_id("built-final") in daemon.images


@pytest.mark.asyncio
async def test_a_container_another_client_made_from_the_runs_image_is_never_removed(tmp_path, monkeypatch):
    """Review P2: Docker copies the image's labels into the container, so they prove nothing about who made it.

    The verifier removes containers only through the steps that made them and
    prove its own (the release, the network peers and a scenario's own
    servers); one still on the image is refused, and it and the image are both
    left.
    """
    daemon = _daemon(monkeypatch)
    output = tmp_path / "evidence"

    async def another_client_runs_the_image(boundary, image, identity, output):
        daemon.container("another", image["Id"], {**image["Config"]["Labels"], LABEL: "another-client"})
        return {"scenario": "complete"}

    with pytest.raises(RuntimeError, match="refusing cleanup"):
        await verifier.run(output, "/fixture.sock", scenario=another_client_runs_the_image)

    custody = _custody(output)
    another = "another".ljust(64, "c")
    assert another in daemon.containers
    assert not any(command[:2] in (["container", "rm"], ["image", "rm"]) for command in daemon.commands)
    assert custody["cleanup_refusals"] == [f"container {another[:12]}: still on an image carrying the run's label; not forced"]
    assert custody["cleanup_confirmed"] is False and custody["outcome"] == "failed"
    assert fake_id("built-final") in daemon.images


def test_the_evidence_pins_the_build_custody_code():
    """Review P3: the helper decides whether cleanup is confirmed, so the run's source identity hashes it."""
    from scripts.verify_visual_browser_sandbox import ROOT, source_identity

    files = source_identity()["build_context_files"]
    helper = (ROOT / "scripts" / "visual_build_custody.py").read_bytes()
    assert files["verification/visual_build_custody.py"] == hashlib.sha256(helper).hexdigest()


@pytest.mark.asyncio
async def test_a_vanished_tag_does_not_confirm_cleanup_while_its_image_remains(tmp_path, monkeypatch):
    """#4671: another client untags the run's image; the image itself stays, found by its label."""
    daemon = _daemon(monkeypatch)
    output = tmp_path / "evidence"

    async def another_client_untags(boundary, image, identity, output):
        daemon.images[image["Id"]]["tags"].clear()
        return {"scenario": "complete"}

    with pytest.raises(RuntimeError, match="owned image cleanup unconfirmed"):
        await verifier.run(output, "/fixture.sock", scenario=another_client_untags)

    custody = _custody(output)
    assert custody["owned_images_left"] == [fake_id("built-final")] == [custody["image_id"]]
    assert custody["cleanup_confirmed"] is False and custody["outcome"] == "failed"
    assert not any(command[:2] == ["image", "rm"] for command in daemon.commands)


@pytest.mark.asyncio
async def test_a_vanished_tag_confirms_cleanup_once_its_images_are_gone(tmp_path, monkeypatch):
    """#4671: another client removes the run's image and its steps; nothing the run built remains."""
    daemon = _daemon(monkeypatch)
    output = tmp_path / "evidence"

    async def another_client_removes(boundary, image, identity, output):
        del daemon.images[fake_id("built-final")], daemon.images[fake_id("built-step")]
        return {"scenario": "complete"}

    custody = await verifier.run(output, "/fixture.sock", scenario=another_client_removes)

    assert custody["cleanup_confirmed"] is True and custody["outcome"] == "passed"
    assert custody["owned_images_left"] == [] and custody["build_orphan_candidates"] == {}


@pytest.mark.asyncio
async def test_custody_never_names_an_image_it_has_not_proven_the_runs(tmp_path, monkeypatch):
    """#4671 follow-up: the tag may name another client's image once the build returns."""
    daemon = _daemon(monkeypatch)
    output = tmp_path / "evidence"
    build = daemon._build

    def build_then_another_client_takes_the_tag(arguments):
        built = build(arguments)
        tag = arguments[arguments.index("--tag") + 1]
        daemon.images[fake_id("built-final")]["tags"].remove(tag)
        daemon.image("foreign", tags=[tag], labels={LABEL + ".proof": "another-run"})
        return built

    daemon._build = build_then_another_client_takes_the_tag
    with pytest.raises(ExceptionGroup) as raised:
        await verifier.run(output, "/fixture.sock", scenario=_passes)

    assert [str(error) for error in raised.value.exceptions] == [
        "image ownership mismatch",
        "refusing cleanup: the run's tag names an image without the run's label",
    ]
    custody = _custody(output)
    assert custody["image_id"] is None
    assert custody["owned_images_left"] == [fake_id("built-final")]
    assert fake_id("foreign") in daemon.images


@pytest.mark.asyncio
async def test_a_tag_gone_as_the_build_returns_leaves_cleanup_unconfirmed(tmp_path, monkeypatch):
    """#4671 follow-up: the tag vanishes before the verifier can read the image's ID."""
    daemon = _daemon(monkeypatch)
    output = tmp_path / "evidence"
    build = daemon._build

    def build_then_another_client_untags(arguments):
        built = build(arguments)
        daemon.images[fake_id("built-final")]["tags"].clear()
        return built

    daemon._build = build_then_another_client_untags
    with pytest.raises(ExceptionGroup) as raised:
        await verifier.run(output, "/fixture.sock", scenario=_passes)

    primary, cleanup = raised.value.exceptions
    assert isinstance(primary, ResourceNotFound)
    assert str(cleanup) == "owned image cleanup unconfirmed; see custody.json"

    custody = _custody(output)
    assert custody["image_id"] is None
    assert custody["owned_images_left"] == [fake_id("built-final")]
    assert custody["cleanup_confirmed"] is False and custody["outcome"] == "failed"
