"""Synthetic proofs for verifier-only conformance capture; no daemon is reached.

They show that the capture hands callers the daemon's exact bytes and errors,
keeps the owned container's inspection before the policy check reads it,
writes nothing about any other resource, and fails closed without skipping
custody or cleanup. Only the opt-in real-daemon run is evidence about Docker.
"""

import asyncio
import errno
import json
import pathlib

import pytest
from kestrel_sdk.resources import ResourceNotFound, ResourceUnsupported

from kestrel_sovereign.execution_custody import execution_error_with_cause
from kestrel_sovereign.visual_computer import docker
from scripts import verify_visual_docker_adapters as verifier
from scripts.visual_conformance_capture import CaptureError, ConformanceCapture
from tests.unit.test_visual_docker_adapters import CID, SCOPE, provider, record, request

IMAGE_ID = "sha256:" + "a" * 64
FOREIGN_IMAGE_ID = "sha256:" + "f" * 64
OWNER = "d" * 64
NAME = "kestrel-visual-" + OWNER
INFO_ARGS = ("info", "--format", "{{json .}}")
VERSION_ARGS = ("version", "--format", "{{json .}}")
# The daemon's clock, which build custody reads just before removing the run's image (rv-4770-1).
CLOCK_ARGS = ("info", "--format", "{{.SystemTime}}")
INFO = {
    "ID": "fixture-daemon",
    "ServerVersion": "29.8.2",
    "OSType": "linux",
    "Architecture": "aarch64",
    "DefaultRuntime": "runc",
    "KernelVersion": "fixture-kernel",
    "Driver": "overlayfs",
    "DriverStatus": [["driver-type", "io.containerd.snapshotter.v1"]],
}
VERSION = {
    "Client": {"Version": "29.8.2"},
    "Server": {
        "Version": "29.8.2",
        "ApiVersion": "fixture-api",
        "Components": [{"Name": "runc", "Version": "fixture-runc"}],
    },
}


def cli(value):
    """Daemon-like bytes: indented and newline-terminated, unlike any re-serialization."""
    return json.dumps(value, indent=4).encode() + b"\n"


def container(owner, status, *, labels=None, cid=CID):
    value = record(owner, running=status == "running")
    value["Id"], value["Name"] = cid, "/kestrel-visual-" + owner
    value["State"]["Status"] = status
    if status != "running":
        value["State"]["Pid"] = 0
    value["Config"]["Labels"].update(labels or {})
    return value


def worker_image(**labels):
    return {
        "Id": IMAGE_ID,
        "Os": "linux",
        "Architecture": "arm64",
        "Config": {
            "Labels": {
                docker.LABEL + ".worker-contract": docker.WORKER_CONTRACT,
                **labels,
            }
        },
    }


@pytest.fixture(autouse=True)
def no_docker_cli(monkeypatch):
    # DockerBoundary looks up a CLI that these tests never run.
    monkeypatch.setattr(docker.shutil, "which", lambda name: "/fixture/docker")


@pytest.fixture(autouse=True)
def synthetic_source(monkeypatch):
    # The real source identity hashes the checkout and runs git; these proofs need a fixed one.
    monkeypatch.setattr(verifier, "source_identity", lambda: {"synthetic": "source"})


class Held:
    """A Docker CLI call that does not return until it is cancelled.

    Cancelled, it does what the boundary's native step does (``_invoke`` in
    docker.py): the CLI process is killed and reaped, then the call reports an
    unknown outcome caused by the cancellation. ``reaping``, when given, delays
    that reap until it is set.
    """

    def __init__(self, *, reaping=None):
        self.started, self.cancelled = asyncio.Event(), asyncio.Event()
        self.reaping = reaping

    async def hold(self, reaped):
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as error:
            self.cancelled.set()
            if self.reaping is not None:
                await self.reaping.wait()
            reaped()
            raise execution_error_with_cause(
                docker.ResourceOutcomeUnknown("docker_transport_outcome_unknown"), error
            )


def fixed_replies(monkeypatch, replies, calls, *, native=False):
    """Replies by exact argv. ``native`` installs them beneath the real
    ``DockerBoundary.invoke``, so its ownership and cancellation handling run."""

    async def invoke(self, arguments, **options):
        calls.append((list(arguments), {} if native else options))
        reply = replies[tuple(arguments)]
        if isinstance(reply, Held):
            await reply.hold(lambda: calls.append((["reaped", *arguments], {})))
        if isinstance(reply, BaseException):
            raise reply
        return reply

    monkeypatch.setattr(docker.DockerBoundary, "_invoke" if native else "invoke", invoke)
    return docker.DockerBoundary("/fixture.sock")


def capture_for(root, owner=OWNER):
    return ConformanceCapture(
        root, label=docker.LABEL, owner=owner, name="kestrel-visual-" + owner
    )


@pytest.mark.asyncio
async def test_wrapped_invoke_returns_the_daemon_bytes_and_errors_unchanged(
    tmp_path, monkeypatch
):
    owned = cli([container(OWNER, "running")])
    absent = ResourceNotFound("docker_resource_absent")
    replies = {
        ("container", "inspect", NAME): owned,
        ("container", "inspect", "missing"): absent,
        ("image", "inspect", IMAGE_ID): cli([worker_image()]),
    }
    calls = []
    boundary = fixed_replies(monkeypatch, replies, calls)
    capture = capture_for(tmp_path / "capture")
    capture.attach(boundary, "verifier")
    for arguments, reply in replies.items():
        if isinstance(reply, BaseException):
            with pytest.raises(ResourceNotFound) as raised:
                await boundary.invoke(list(arguments), timeout=7)
            assert raised.value is reply
        else:
            assert await boundary.invoke(list(arguments), timeout=7) is reply
    # The adapter's own parser gets the record it would get without capture.
    assert await boundary.inspect(NAME) == json.loads(owned)[0]
    assert calls == [(list(arguments), {"timeout": 7}) for arguments in replies] + [
        (["container", "inspect", NAME], {})
    ]
    assert {
        (tmp_path / "capture" / o["file"]).read_bytes() for o in capture.observations
    } == {owned}
    with pytest.raises(CaptureError):
        capture.attach(boundary, "again")


@pytest.mark.asyncio
async def test_unrelated_resources_are_never_written_or_summarized(
    tmp_path, monkeypatch
):
    other_run = "f" * 64
    peer = {
        "Id": "e" * 64,
        "Name": "/peer-marker",
        "Config": {"Labels": {"io.kestrel.visual-network-proof": "x"}},
        "HostConfig": {"SecurityOpt": []},
        "State": {"Status": "running"},
    }
    replies = {
        ("container", "inspect", "peer-marker"): cli([peer]),
        ("container", "inspect", "other-run"): cli(
            [container(other_run, "running", cid="1" * 64)]
        ),
        ("container", "inspect", "unlabelled-marker"): cli(
            [{"Id": "2" * 64, "Config": {"Labels": None}}]
        ),
        ("container", "inspect", "garbage-marker"): b"not json",
        # Not containers, even though they carry this run's owner value.
        ("image", "inspect", IMAGE_ID): cli([worker_image(**{docker.LABEL: OWNER})]),
        ("network", "inspect", "network-marker"): cli(
            [{"Labels": {docker.LABEL: OWNER}}]
        ),
        ("volume", "inspect", "volume-marker"): cli(
            [{"Labels": {docker.LABEL: OWNER}}]
        ),
        INFO_ARGS: cli(INFO),
    }
    boundary = fixed_replies(monkeypatch, replies, [])
    capture = capture_for(tmp_path / "capture")
    capture.attach(boundary, "verifier")
    for arguments, reply in replies.items():
        assert await boundary.invoke(list(arguments)) is reply
    assert list((tmp_path / "capture").iterdir()) == []
    assert (
        capture.observations == []
        and capture.failures == []
        and capture.container_id is None
    )
    summary = json.dumps(capture.summary())
    for marker in (
        "peer-marker",
        "e" * 64,
        other_run,
        "1" * 64,
        "2" * 64,
        "network-marker",
        "volume-marker",
        "a" * 64,
    ):
        assert marker not in summary


@pytest.mark.parametrize(
    ("target", "raw", "reason"),
    [
        # The owned name now describes another run's container.
        pytest.param(
            NAME,
            cli([container("f" * 64, "running", cid="1" * 64)]),
            "owned_inspection_not_exclusive",
            id="owned-name-held-by-another-run",
        ),
        # The owned container arrives alongside another container.
        pytest.param(
            "both",
            cli(
                [
                    container(OWNER, "running"),
                    container("f" * 64, "running", cid="1" * 64),
                ]
            ),
            "owned_inspection_not_exclusive",
            id="owned-alongside-another-container",
        ),
        pytest.param(
            NAME, cli([]), "owned_inspection_not_exclusive", id="owned-name-empty-reply"
        ),
        pytest.param(
            NAME,
            b"not json",
            "owned_inspection_unparseable",
            id="owned-name-unparseable",
        ),
        # Owner label without the deterministic name proves nothing.
        pytest.param(
            "renamed",
            cli([{**container(OWNER, "running"), "Name": "/renamed"}]),
            "owned_inspection_identity_unproven",
            id="owner-label-without-owned-name",
        ),
    ],
)
@pytest.mark.asyncio
async def test_owned_reply_that_is_not_provably_only_ours_fails_closed_unwritten(
    tmp_path, monkeypatch, target, raw, reason
):
    boundary = fixed_replies(monkeypatch, {("container", "inspect", target): raw}, [])
    capture = capture_for(tmp_path / "capture")
    capture.attach(boundary, "verifier")
    assert await boundary.invoke(["container", "inspect", target]) is raw
    assert list((tmp_path / "capture").iterdir()) == []
    assert capture.failures == [reason] and capture.observations == []
    assert "1" * 64 not in json.dumps(capture.summary())
    with pytest.raises(CaptureError, match=reason):
        capture.require_intact()


@pytest.mark.asyncio
async def test_owned_inspections_are_kept_byte_exact_per_stage_and_identity_is_fixed(
    tmp_path, monkeypatch
):
    created, running = (
        cli([container(OWNER, "created")]),
        cli([container(OWNER, "running")]),
    )
    replaced = cli([container(OWNER, "running", cid="b" * 64)])
    replies = {
        ("container", "inspect", NAME): created,
        ("container", "inspect", CID): running,
        ("container", "inspect", "replaced"): replaced,
    }
    boundary = fixed_replies(monkeypatch, replies, [])
    root = tmp_path / "capture"
    capture = capture_for(root)
    capture.attach(boundary, "provider")
    for target in (NAME, NAME, CID):
        await boundary.invoke(["container", "inspect", target])
    assert sorted(path.read_bytes() for path in root.iterdir()) == sorted(
        [created, running]
    )
    assert [(o["stage"], o["target"], o["source"]) for o in capture.observations] == [
        ("created", "name", "provider"),
        ("created", "name", "provider"),
        ("running", "id", "provider"),
    ]
    assert capture.container_id == CID and capture.failures == []
    # A different container under this run's identity is refused, not kept.
    assert await boundary.invoke(["container", "inspect", "replaced"]) is replaced
    assert (
        capture.failures == ["owned_container_identity_changed"]
        and len(list(root.iterdir())) == 2
    )


@pytest.mark.asyncio
async def test_incomplete_owned_inspection_is_kept_but_fails_closed(
    tmp_path, monkeypatch
):
    value = container(OWNER, "running")
    del value["HostConfig"]["SecurityOpt"]
    raw = cli([value])
    boundary = fixed_replies(monkeypatch, {("container", "inspect", NAME): raw}, [])
    capture = capture_for(tmp_path / "capture")
    capture.attach(boundary, "verifier")
    assert await boundary.invoke(["container", "inspect", NAME]) is raw
    assert [path.read_bytes() for path in (tmp_path / "capture").iterdir()] == [raw]
    assert capture.failures == ["owned_inspection_incomplete"]


def daemon_replies(info, version):
    replies = {INFO_ARGS[0]: cli(info), VERSION_ARGS[0]: cli(version)}

    async def invoke(arguments):
        return replies[arguments[0]]

    return invoke, replies


@pytest.mark.parametrize(
    ("info", "version"),
    [
        pytest.param([INFO], VERSION, id="info-not-an-object"),
        pytest.param({**INFO, "ID": ""}, VERSION, id="info-without-daemon-id"),
        pytest.param(
            {key: value for key, value in INFO.items() if key != "ServerVersion"},
            VERSION,
            id="info-without-server-version",
        ),
        pytest.param(
            INFO,
            {"Client": VERSION["Client"], "Server": None},
            id="version-without-server",
        ),
        pytest.param(
            INFO,
            {"Server": {**VERSION["Server"], "Version": "29.10.2"}},
            id="version-disagrees-with-info",
        ),
    ],
)
@pytest.mark.asyncio
async def test_unproven_daemon_facts_fail_closed_and_stay_retained(
    tmp_path, info, version
):
    invoke, replies = daemon_replies(info, version)
    root = tmp_path / "capture"
    capture = capture_for(root)
    with pytest.raises(CaptureError, match="one daemon"):
        await capture.capture_daemon(invoke, "start")
    assert (
        capture.failures == ["daemon_start_facts_unproven"] and not capture.complete()
    )
    assert (root / "daemon-start-info.private.json").read_bytes() == replies["info"]
    assert (root / "daemon-start-version.private.json").read_bytes() == replies[
        "version"
    ]


@pytest.mark.asyncio
async def test_daemon_facts_bind_one_unchanged_daemon(tmp_path):
    capture = capture_for(tmp_path / "capture")
    invoke, _ = daemon_replies(INFO, VERSION)
    await capture.capture_daemon(invoke, "start")
    assert capture.daemon["start"]["identity"]["info"]["ServerVersion"] == "29.8.2"
    assert (
        capture.daemon["start"]["identity"]["server"]["Components"]
        == VERSION["Server"]["Components"]
    )
    with pytest.raises(CaptureError):
        await capture.capture_daemon(invoke, "start")
    changed, _ = daemon_replies({**INFO, "ID": "replacement-daemon"}, VERSION)
    with pytest.raises(CaptureError, match="changed") as raised:
        await capture.capture_daemon(changed, "final")
    assert raised.value.reasons == ("daemon_changed_during_run",)
    assert capture.failures == ["daemon_changed_during_run"]
    with pytest.raises(CaptureError):
        await capture.capture_daemon(invoke, "final")


@pytest.mark.asyncio
async def test_final_snapshot_is_still_taken_after_a_failed_start(tmp_path):
    capture = capture_for(tmp_path / "capture")
    unproven, _ = daemon_replies([INFO], VERSION)
    with pytest.raises(CaptureError):
        await capture.capture_daemon(unproven, "start")
    invoke, replies = daemon_replies(INFO, VERSION)
    await capture.capture_daemon(
        invoke, "final"
    )  # Nothing proven to compare against; kept, not judged.
    assert (
        tmp_path / "capture" / "daemon-final-info.private.json"
    ).read_bytes() == replies["info"]
    assert (
        capture.failures == ["daemon_start_facts_unproven"] and not capture.complete()
    )
    with pytest.raises(CaptureError):
        await capture.capture_daemon(invoke, "start")


@pytest.mark.asyncio
async def test_unavailable_daemon_is_a_capture_refusal_that_keeps_its_cause(tmp_path):
    capture = capture_for(tmp_path / "capture")
    failure = docker.DockerCommandError(
        "docker_operation_outcome_unknown", diagnostics=b"private"
    )

    async def invoke(arguments):
        raise failure

    with pytest.raises(CaptureError) as raised:
        await capture.capture_daemon(invoke, "final")
    assert raised.value.__cause__ is failure and raised.value.reasons == (
        "daemon_final_info_unavailable",
    )
    assert "private" not in str(raised.value)


async def drive_acquire(monkeypatch, req, root, *, admitted):
    p = provider()
    quote = await p.quote(req)
    owner = docker._identity(SCOPE, req.request_id)
    name = "kestrel-visual-" + owner
    labels = {
        docker.LABEL + ".request": req.digest(),
        docker.LABEL + ".quote": docker._quote_hash(quote),
    }
    created = container(owner, "created", labels=labels)
    if not admitted:
        created["HostConfig"]["NetworkMode"] = (
            "host"  # The reviewed policy must refuse this map.
        )
    created_raw = cli([created])
    replies = {
        INFO_ARGS: cli(INFO),
        ("image", "inspect", IMAGE_ID): cli([worker_image()]),
        ("start", CID): (CID + "\n").encode(),
        ("container", "inspect", CID): cli(
            [container(owner, "running", labels=labels)]
        ),
    }
    calls, exists = [], []

    async def invoke(self, arguments, **options):
        calls.append(list(arguments))
        if arguments[0] == "create":
            exists.append(True)
            return (CID + "\n").encode()
        if arguments == ["container", "inspect", name]:
            if not exists:
                raise ResourceNotFound("docker_resource_absent")
            return created_raw
        return replies[tuple(arguments)]

    monkeypatch.setattr(docker.DockerBoundary, "invoke", invoke)
    capture = None
    if root is not None:
        capture = ConformanceCapture(root, label=docker.LABEL, owner=owner, name=name)
        capture.attach(p.boundary, "provider")
    try:
        outcome = await p.acquire(req, quote)
    except RuntimeError as error:
        outcome = error
    return outcome, calls, capture, created_raw


@pytest.mark.parametrize(
    "admitted",
    [pytest.param(True, id="admitted"), pytest.param(False, id="policy-refused")],
)
@pytest.mark.asyncio
async def test_acquire_is_unchanged_and_capture_precedes_the_policy_check(
    tmp_path, monkeypatch, admitted
):
    req = request()
    plain, plain_calls, _, _ = await drive_acquire(
        monkeypatch, req, None, admitted=admitted
    )
    outcome, calls, capture, created_raw = await drive_acquire(
        monkeypatch, req, tmp_path / "capture", admitted=admitted
    )
    assert calls == plain_calls
    assert capture.failures == []
    if admitted:
        assert outcome == plain and outcome.provider_resource_id == CID
        assert [o["stage"] for o in capture.observations] == ["created", "running"]
    else:
        assert type(outcome) is type(plain) is RuntimeError and str(outcome) == str(
            plain
        )
        assert "isolated" in str(outcome)
        assert not any(arguments[0] == "start" for arguments in calls)
        # Retained before verify_container read it, byte for byte.
        assert [o["stage"] for o in capture.observations] == ["created"]
        assert (
            tmp_path / "capture" / capture.observations[0]["file"]
        ).read_bytes() == created_raw


@pytest.mark.asyncio
async def test_capture_is_refused_for_scenarios_before_any_evidence_or_daemon_call(
    tmp_path,
):
    output = tmp_path / "evidence"

    async def scenario(*arguments):
        raise AssertionError("the scenario must not run")

    with pytest.raises(ValueError, match="adapter acceptance"):
        await verifier.run(output, "/must-not-connect", scenario=scenario, capture=True)
    assert not output.exists()


class ScriptedDaemon:
    """A synthetic daemon for one verifier run, with scripted refusal and cleanup conditions.

    Each call is kept with the custody state on disk when it was made, so tests
    can see what had been recorded before each Docker operation.
    """

    def __init__(
        self,
        output,
        *,
        info=INFO,
        version=VERSION,
        refuse_created=True,
        at_cleanup=None,
        rm_error=None,
        image_rm_error=None,
        after_cleanup_info=None,
        build_error=None,
        on_call=None,
        hold_when=None,
        interrupted_effect=None,
    ):
        self.custody_path = output / "custody.json"
        self.info, self.version, self.refuse_created = info, version, refuse_created
        self.at_cleanup, self.rm_error, self.image_rm_error = (
            at_cleanup,
            rm_error,
            image_rm_error,
        )
        self.after_cleanup_info = after_cleanup_info
        # on_call(daemon, argv) runs as each call arrives; a call matching
        # hold_when(argv) is Held until cancelled, and interrupted_effect(daemon,
        # argv) then lands its effect anyway, as a daemon may after the CLI dies.
        self.build_error, self.on_call = build_error, on_call
        self.hold_when, self.interrupted_effect = hold_when, interrupted_effect
        self.held, self.interrupted = Held(), []
        self.calls, self.identity, self.owner, self.created_raw = [], None, None, None
        self.tag = None
        self.labels = None
        self.image_present = self.container_present = self.refused = self.cleaned = (
            False
        )
        self.running = False

    def _custody(self):
        if not self.custody_path.exists():
            return None
        custody = json.loads(self.custody_path.read_text())
        return custody["custody_state"], custody["cleanup_confirmed"]

    def argv(self):
        return [arguments for arguments, _ in self.calls]

    def _images(self):
        """Each image present, by ID: its proof label and its tags.

        "foreign" moves the run's tag to another run's image, which has its
        own ID; the run's image stays, untagged. "gone" removes both.
        """
        if not self.image_present or (self.refused and self.at_cleanup == "gone"):
            return {}
        proof = docker.LABEL + ".proof"
        if self.refused and self.at_cleanup == "foreign":
            return {
                IMAGE_ID: ({proof: self.identity}, []),
                FOREIGN_IMAGE_ID: ({proof: "another-run"}, [self.tag]),
            }
        return {IMAGE_ID: ({proof: self.identity}, [self.tag])}

    async def invoke(self, boundary, arguments, **options):
        self.calls.append((list(arguments), self._custody()))
        if self.on_call is not None:
            self.on_call(self, list(arguments))
        if self.hold_when is not None and self.hold_when(list(arguments)):

            def reaped():
                self.interrupted.append(list(arguments))
                if self.interrupted_effect is not None:
                    self.interrupted_effect(self, list(arguments))

            await self.held.hold(reaped)
        if tuple(arguments) == INFO_ARGS:
            current = (
                self.after_cleanup_info
                if self.cleaned and self.after_cleanup_info is not None
                else self.info
            )
            if isinstance(current, BaseException):
                raise current
            return cli(current)
        if tuple(arguments) == VERSION_ARGS:
            return cli(self.version)
        if tuple(arguments) == CLOCK_ARGS:
            return b"2026-12-28T00:00:00Z\n"  # As Docker prints a whole second: no fraction (#4777).
        if arguments[0] == "build":
            self.identity = arguments[arguments.index("--label") + 1].partition("=")[2]
            self.tag = arguments[arguments.index("--tag") + 1]
            if self.build_error is not None:
                raise self.build_error
            self.image_present = True
            return b"built\n"
        if arguments[:2] == ["image", "inspect"]:
            found = [
                (image_id, labels, tags)
                for image_id, (labels, tags) in self._images().items()
                if arguments[2] == image_id or arguments[2] in tags
            ]
            if not found:
                raise ResourceNotFound("docker_resource_absent")
            ((image_id, labels, tags),) = found
            return cli([{**worker_image(**labels), "Id": image_id, "RepoTags": tags}])
        if arguments[:4] == ["image", "ls", "-aq", "--no-trunc"]:
            images, filters = self._images(), arguments[4:]
            if filters:
                assert filters[0] == "--filter" and len(filters) == 2, arguments
                key, value = filters[1].removeprefix("label=").split("=", 1)
                images = {i: m for i, m in images.items() if m[0].get(key) == value}
            return "".join(image_id + "\n" for image_id in images).encode()
        if arguments[:4] == ["ps", "-aq", "--no-trunc", "--filter"]:
            kind, value = arguments[4].split("=", 1)
            if not self.container_present or (self.refused and self.at_cleanup):
                # "gone" and "foreign" both took the run's container away; the
                # foreign one is on another image and carries another proof.
                return b""
            if kind == "ancestor":
                return (CID + "\n").encode() if value == IMAGE_ID and value in self._images() else b""
            key, wanted = value.split("=", 1)
            return (CID + "\n").encode() if (self.labels or {}).get(key) == wanted else b""
        if arguments[:2] == ["image", "rm"]:
            if self.image_rm_error is not None:
                raise self.image_rm_error
            if self.container_present:
                raise docker.DockerCommandError(
                    "docker_operation_outcome_unknown",
                    diagnostics=b"Error response from daemon: conflict: unable to remove "
                    b"repository reference: container is using its referenced image\n",
                )
            self.image_present, self.cleaned = False, True
            return b"Untagged\n"
        if arguments[0] == "create":
            labels = dict(
                arguments[index + 1].split("=", 1)
                for index, value in enumerate(arguments)
                if value == "--label"
            )
            self.owner = labels[docker.LABEL]
            # Docker copies the image's labels into the container, the run's
            # proof label among them.
            image_labels, _ = self._images()[IMAGE_ID]
            self.labels = labels = {**worker_image(**image_labels)["Config"]["Labels"], **labels}
            created = container(self.owner, "created", labels=labels)
            if self.refuse_created:
                created["HostConfig"]["NetworkMode"] = (
                    "host"  # The reviewed policy refuses this map.
                )
            self.created_raw, self.container_present = cli([created]), True
            return (CID + "\n").encode()
        if arguments[0] == "start":
            self.running = True  # Reached only when the reviewed policy admitted the record.
            return (CID + "\n").encode()
        if arguments[:2] == ["container", "inspect"]:
            if not self.container_present or (
                self.refused and self.at_cleanup == "gone"
            ):
                raise ResourceNotFound("docker_resource_absent")
            if self.refused and self.at_cleanup == "foreign":
                # The owned name now holds another run's container, on that
                # run's image and carrying the labels it copied from it.
                foreign_labels, _ = self._images()[FOREIGN_IMAGE_ID]
                foreign = container(
                    "f" * 64,
                    "created",
                    cid="1" * 64,
                    labels=worker_image(**foreign_labels)["Config"]["Labels"],
                )
                return cli(
                    [
                        {
                            **foreign,
                            "Image": FOREIGN_IMAGE_ID,
                            "Name": "/kestrel-visual-" + self.owner,
                        }
                    ]
                )
            if self.running:
                return cli([container(self.owner, "running", labels=self.labels)])
            self.refused = True  # Cleanup follows the adapters' refusal of this record.
            return self.created_raw
        if arguments[:3] == ["container", "rm", "--force"]:
            if self.rm_error is not None:
                raise self.rm_error
            self.container_present = self.running = False
            return (CID + "\n").encode()
        raise AssertionError(arguments)


def install(monkeypatch, daemon):
    monkeypatch.setattr(
        docker.DockerBoundary,
        "invoke",
        lambda self, arguments, **options: daemon.invoke(self, arguments, **options),
    )


def install_native(monkeypatch, daemon):
    """Install the daemon beneath the real ``DockerBoundary.invoke``, whose
    ownership and cancellation handling then run as they do in production."""
    monkeypatch.setattr(
        docker.DockerBoundary,
        "_invoke",
        lambda self, arguments, **options: daemon.invoke(self, arguments, **options),
    )


class CustodyWrites:
    """Refuses the next ``arm()``-ed custody.json writes, at open, as a revoked
    directory would: the file keeps its previous content."""

    def __init__(self, monkeypatch):
        self.armed, self.refused = 0, []
        original = pathlib.Path.write_text

        def write_text(path, data, *args, **kwargs):
            if path.name == "custody.json" and self.armed:
                self.armed -= 1
                refusal = PermissionError(errno.EACCES, "synthetic custody refusal")
                self.refused.append(refusal)
                raise refusal
            return original(path, data, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "write_text", write_text)

    def arm(self):
        self.armed += 1


def custody_of(output):
    return json.loads((output / "custody.json").read_text())


def assert_final_snapshot_is_last(daemon):
    """The post-cleanup snapshot is the last Docker call, taken while custody was still provisional."""
    (info, info_state), (version, version_state) = daemon.calls[-2:]
    assert (tuple(info), tuple(version)) == (INFO_ARGS, VERSION_ARGS)
    assert info_state[0] == version_state[0] == "provisional"
    cleanup = [
        index
        for index, arguments in enumerate(daemon.argv())
        if arguments[:2] in (["container", "rm"], ["image", "rm"])
    ]
    assert all(index < len(daemon.calls) - 2 for index in cleanup)
    return info_state


async def refused_run(monkeypatch, output, *, capture, error=RuntimeError, **script):
    daemon = ScriptedDaemon(output, **script)
    install(monkeypatch, daemon)
    with pytest.raises(error) as raised:
        await verifier.run(output, "/fixture.sock", capture=capture)
    return daemon, custody_of(output), raised.value


@pytest.mark.asyncio
async def test_policy_refused_run_keeps_owned_evidence_custody_and_cleanup(
    tmp_path, monkeypatch
):
    plain, plain_custody, plain_error = await refused_run(
        monkeypatch, tmp_path / "plain", capture=False
    )
    daemon, custody, error = await refused_run(
        monkeypatch, tmp_path / "captured", capture=True
    )
    assert "isolated" in str(error) and "isolated" in str(plain_error)
    # Capture adds only the start and final daemon snapshots; every other command is unchanged.
    assert [arguments[:2] for arguments in daemon.argv()[:2]] == [
        ["info", "--format"],
        ["version", "--format"],
    ]
    assert [arguments[:2] for arguments in daemon.argv()[2:-2]] == [
        arguments[:2] for arguments in plain.argv()
    ]
    assert not any(arguments[0] == "start" for arguments in daemon.argv())
    assert assert_final_snapshot_is_last(daemon) == ("provisional", True)
    assert custody["cleanup_confirmed"] is plain_custody["cleanup_confirmed"] is True
    assert custody["custody_state"] == plain_custody["custody_state"] == "final"
    assert custody["outcome"] == plain_custody["outcome"] == "failed"
    assert custody["failures"]["primary"]["type"] == "RuntimeError"
    assert custody["failures"]["cleanup"] == custody["failures"]["capture"] == []
    assert (
        custody["unknown_container_id"] == CID
        and not daemon.container_present
        and not daemon.image_present
    )
    summary = custody["conformance_capture"]
    assert summary["complete"] is False and summary["failures"] == []
    assert summary["daemon_phases_attempted"] == ["start", "final"]
    assert summary["daemon_unchanged"] is True
    assert [(o["source"], o["stage"]) for o in summary["observations"]] == [
        ("provider", "created"),
        ("verifier", "created"),
    ]
    root = tmp_path / "captured" / "conformance"
    assert sorted(path.name for path in root.iterdir()) == sorted(
        [
            "daemon-start-info.private.json",
            "daemon-start-version.private.json",
            "daemon-final-info.private.json",
            "daemon-final-version.private.json",
            summary["observations"][0]["file"],
        ]
    )
    assert (
        root / summary["observations"][0]["file"]
    ).read_bytes() == daemon.created_raw
    assert "conformance_capture" not in plain_custody


@pytest.mark.asyncio
async def test_unadmitted_engine_is_recorded_but_refused_before_any_container_exists(
    tmp_path, monkeypatch
):
    candidate_info = {**INFO, "ServerVersion": "29.11.0"}
    candidate_version = {
        **VERSION,
        "Server": {**VERSION["Server"], "Version": "29.11.0"},
    }
    daemon, custody, error = await refused_run(
        monkeypatch,
        tmp_path / "evidence",
        capture=True,
        error=ResourceUnsupported,
        info=candidate_info,
        version=candidate_version,
    )
    assert str(error) == "unsupported_docker_platform_requires_real_conformance"
    assert not any(arguments[0] in {"create", "start"} for arguments in daemon.argv())
    assert_final_snapshot_is_last(daemon)
    summary = custody["conformance_capture"]
    start_info = tmp_path / "evidence" / "conformance" / summary["daemon"]["start"]["info"]["file"]
    assert json.loads(start_info.read_bytes())["ServerVersion"] == "29.11.0"
    assert (
        summary["observations"] == []
        and summary["failures"] == []
        and summary["complete"] is False
    )
    assert custody["outcome"] == "failed" and custody["cleanup_confirmed"] is True
    assert "unknown_container_id" not in custody


@pytest.mark.asyncio
async def test_unproven_daemon_stops_the_run_before_any_build_and_still_finalizes(
    tmp_path, monkeypatch
):
    daemon, custody, error = await refused_run(
        monkeypatch,
        tmp_path / "evidence",
        capture=True,
        error=ExceptionGroup,
        info=[INFO],
    )
    # The daemon is still unproven at the final snapshot: both failures are kept, neither hides the other.
    assert [failure.reasons for failure in error.exceptions] == [
        ("daemon_start_facts_unproven",),
        ("daemon_final_facts_unproven",),
    ]
    assert not any(arguments[0] in {"build", "create"} for arguments in daemon.argv())
    assert_final_snapshot_is_last(daemon)
    # No snapshot proves which daemon answered cleanup, so cleanup is unconfirmed.
    assert custody["cleanup_confirmed"] is False and "result" not in custody
    assert custody["custody_state"] == "final" and custody["outcome"] == "failed"
    assert custody["conformance_capture"]["failures"] == [
        "daemon_start_facts_unproven",
        "daemon_final_facts_unproven",
    ]
    # The start refusal is the primary failure and is not repeated among the capture failures.
    assert [failure["message"] for failure in custody["failures"]["capture"]] == [
        str(error.exceptions[1])
    ]


@pytest.mark.asyncio
async def test_unproven_start_alone_is_raised_unchanged(tmp_path, monkeypatch):
    daemon = ScriptedDaemon(tmp_path / "evidence")
    replies = iter(
        [[INFO], INFO]
    )  # Unproven at start, proven again by the final snapshot.

    async def invoke(self, arguments, **options):
        if tuple(arguments) == INFO_ARGS:
            daemon.info = next(replies)
        return await daemon.invoke(self, arguments, **options)

    monkeypatch.setattr(docker.DockerBoundary, "invoke", invoke)
    with pytest.raises(CaptureError) as raised:
        await verifier.run(tmp_path / "evidence", "/fixture.sock", capture=True)
    assert raised.value.reasons == ("daemon_start_facts_unproven",)
    custody = custody_of(tmp_path / "evidence")
    assert custody["outcome"] == "failed" and custody["failures"]["capture"] == []
    assert_final_snapshot_is_last(daemon)


@pytest.mark.asyncio
async def test_already_gone_resources_need_no_removal_and_confirm_cleanup(
    tmp_path, monkeypatch
):
    daemon, custody, error = await refused_run(
        monkeypatch, tmp_path / "evidence", capture=True, at_cleanup="gone"
    )
    assert "isolated" in str(error)
    assert not any(
        arguments[1] == "rm" for arguments in daemon.argv() if len(arguments) > 1
    )
    assert custody["cleanup_confirmed"] is True and custody["outcome"] == "failed"
    assert "unknown_container_id" not in custody
    assert_final_snapshot_is_last(daemon)


@pytest.mark.asyncio
async def test_cleanup_failure_is_kept_beside_the_primary_failure(
    tmp_path, monkeypatch
):
    rm_error = docker.DockerCommandError(
        "docker_operation_outcome_unknown", diagnostics=b"daemon-diagnostic-marker"
    )
    daemon, custody, error = await refused_run(
        monkeypatch,
        tmp_path / "evidence",
        capture=True,
        error=ExceptionGroup,
        rm_error=rm_error,
    )
    assert isinstance(error.exceptions[0], RuntimeError) and "isolated" in str(
        error.exceptions[0]
    )
    # The image step still ran: one failed step never stops the next. It
    # found the container the failed release left on the image, forced
    # nothing, and left both.
    refusal = error.exceptions[2]
    assert error.exceptions[1] is rm_error and len(error.exceptions) == 3
    assert type(refusal) is RuntimeError and str(refusal) == f"refusing cleanup: container {CID[:12]}: still on an image carrying the run's label; not forced"
    assert daemon.argv().count(["container", "rm", "--force", CID]) == 1  # The release's own.
    assert not any(arguments[:2] == ["image", "rm"] for arguments in daemon.argv())
    assert daemon.container_present and daemon.image_present
    assert custody["owned_containers_left"] == [CID]
    assert assert_final_snapshot_is_last(daemon) == ("provisional", False)
    assert custody["cleanup_confirmed"] is False and custody["outcome"] == "failed"
    assert [failure["type"] for failure in custody["failures"]["cleanup"]] == [
        "DockerCommandError",
        "RuntimeError",
    ]
    assert "daemon-diagnostic-marker" not in json.dumps(custody)


@pytest.mark.asyncio
async def test_resources_that_are_no_longer_provably_ours_are_never_removed(
    tmp_path, monkeypatch
):
    daemon, custody, error = await refused_run(
        monkeypatch,
        tmp_path / "evidence",
        capture=True,
        error=ExceptionGroup,
        at_cleanup="foreign",
    )
    # Cleanup refuses both resources, and the capture separately refuses the foreign record it saw.
    assert [str(failure) for failure in error.exceptions[1:]] == [
        "refusing cleanup of unowned container",
        "refusing cleanup: the run's tag names an image without the run's label",
        "conformance capture refused: owned_inspection_not_exclusive",
    ]
    # The run's own image, untagged by the move, is left and named.
    assert custody["owned_images_left"] == [IMAGE_ID]
    assert not any(
        path.name.startswith("container-") and path.read_bytes() != daemon.created_raw
        for path in (tmp_path / "evidence" / "conformance").iterdir()
    )
    assert not any(
        arguments[1] == "rm" for arguments in daemon.argv() if len(arguments) > 1
    )
    assert (
        custody["cleanup_confirmed"] is False and "unknown_container_id" not in custody
    )
    assert "1" * 64 not in json.dumps(custody)
    assert_final_snapshot_is_last(daemon)


@pytest.mark.asyncio
async def test_daemon_identity_change_during_cleanup_fails_the_run(
    tmp_path, monkeypatch
):
    daemon, custody, error = await refused_run(
        monkeypatch,
        tmp_path / "evidence",
        capture=True,
        error=ExceptionGroup,
        after_cleanup_info={**INFO, "ID": "replacement-daemon"},
    )
    assert [type(failure) for failure in error.exceptions] == [
        RuntimeError,
        CaptureError,
    ]
    assert error.exceptions[1].reasons == ("daemon_changed_during_run",)
    # Cleanup's not-found replies may have come from a daemon that never held
    # this run's resources, so they cannot confirm cleanup.
    assert custody["cleanup_confirmed"] is False and custody["outcome"] == "failed"
    assert custody["conformance_capture"]["failures"] == ["daemon_changed_during_run"]
    assert assert_final_snapshot_is_last(daemon) == ("provisional", True)


@pytest.mark.asyncio
async def test_final_snapshot_failure_fails_the_run_and_nothing_follows_it(
    tmp_path, monkeypatch
):
    unavailable = docker.DockerCommandError("docker_operation_outcome_unknown")
    daemon, custody, error = await refused_run(
        monkeypatch,
        tmp_path / "evidence",
        capture=True,
        error=ExceptionGroup,
        after_cleanup_info=unavailable,
    )
    snapshot_error = error.exceptions[1]
    assert (
        snapshot_error.reasons == ("daemon_final_info_unavailable",)
        and snapshot_error.__cause__ is unavailable
    )
    # The failed info read was the last Docker call: no version read, nothing after.
    assert (
        daemon.argv()[-1] == list(INFO_ARGS) and daemon.calls[-1][1][0] == "provisional"
    )
    assert custody["failures"]["capture"][0]["cause"] == "DockerCommandError"
    assert custody["custody_state"] == "final" and custody["outcome"] == "failed"
    assert "final" not in custody["conformance_capture"]["daemon"]
    assert custody["cleanup_confirmed"] is False


async def scenario_run(monkeypatch, output, **script):
    daemon = ScriptedDaemon(output, **script)
    install(monkeypatch, daemon)

    async def scenario(boundary, image, identity, evidence):
        return {"synthetic": True}

    return daemon, verifier.run(output, "/fixture.sock", scenario=scenario)


@pytest.mark.asyncio
async def test_scenario_run_passes_only_after_confirmed_cleanup(tmp_path, monkeypatch):
    daemon, pending = await scenario_run(monkeypatch, tmp_path / "evidence")
    custody = await pending
    assert custody["outcome"] == "passed" and custody["custody_state"] == "final"
    assert (
        custody["cleanup_confirmed"] is True and custody["failures"]["primary"] is None
    )
    # Every image is listed immediately after the removal, and the images it
    # took are exactly the run's (rv-4674-1).
    removal = daemon.argv().index(["image", "rm", custody["image_tag"]])
    assert daemon.argv()[removal + 1] == ["image", "ls", "-aq", "--no-trunc"]
    assert custody["image_removal"]["removed"] == custody["image_removal"]["proven"] == [IMAGE_ID]
    assert custody["image_store"] == {"driver": "overlayfs", "driver_type": "io.containerd.snapshotter.v1"}
    assert custody_of(tmp_path / "evidence") == custody


@pytest.mark.asyncio
async def test_scenario_result_does_not_pass_when_cleanup_fails(tmp_path, monkeypatch):
    image_rm_error = docker.DockerCommandError("docker_operation_outcome_unknown")
    daemon, pending = await scenario_run(
        monkeypatch, tmp_path / "evidence", image_rm_error=image_rm_error
    )
    with pytest.raises(docker.DockerCommandError) as raised:
        await pending
    assert raised.value is image_rm_error and daemon.argv()[-1] == [
        "image",
        "rm",
        custody_of(tmp_path / "evidence")["image_tag"],
    ]
    custody = custody_of(tmp_path / "evidence")
    assert (
        "result" in custody
        and custody["outcome"] == "failed"
        and custody["cleanup_confirmed"] is False
    )


class Finalization:
    """``_finalize`` against a fake daemon, after a synthetic body with chosen stages and outcome."""

    def __init__(self, tmp_path, monkeypatch):
        self.monkeypatch, self.records = monkeypatch, []
        self.calls, self.persistence_errors = [], []
        self.custody = {
            "custody_state": "provisional",
            "outcome": None,
            "cleanup_confirmed": False,
        }
        self.recorder = capture_for(tmp_path / "capture")

    async def prepare(self, *, stages, result=True, native=False, extra=None):
        replies = {
            INFO_ARGS: cli(INFO),
            VERSION_ARGS: cli(VERSION),
            ("container", "rm", "--force", CID): (CID + "\n").encode(),
            **{
                ("container", "inspect", stage): cli([container(OWNER, stage)])
                for stage in stages
            },
            **(extra or {}),
        }
        self.boundary = fixed_replies(
            self.monkeypatch, replies, self.calls, native=native
        )
        await self.recorder.capture_daemon(self.boundary.invoke, "start")
        self.recorder.attach(self.boundary, "verifier")
        for stage in stages:
            await self.boundary.invoke(["container", "inspect", stage])
        if result:
            self.custody["result"] = {"synthetic": True}
        del self.calls[:]

    def record(self):
        self.records.append((len(self.calls), dict(self.custody)))

    async def run(self, *, primary=None, uncertain=False, steps=(), holding=None):
        async def remove():
            await self.boundary.invoke(["container", "rm", "--force", CID])

        async def cleanup(errors):
            # The verifier's order: join a body call still running, then remove.
            await verifier._attempt(lambda: verifier._join_task(holding, primary), errors)
            for step in (remove, *steps):
                await verifier._attempt(step, errors)

        await verifier._finalize(
            boundary=self.boundary,
            custody=self.custody,
            record=self.record,
            recorder=self.recorder,
            primary=primary,
            uncertain=uncertain,
            cleanup=cleanup,
            persistence_errors=self.persistence_errors,
        )

    def argv(self):
        return [arguments for arguments, _ in self.calls]


def failing(error):
    async def step():
        raise error

    return step


@pytest.mark.asyncio
async def test_complete_run_passes_with_the_snapshot_as_its_last_docker_operation(
    tmp_path, monkeypatch
):
    final = Finalization(tmp_path, monkeypatch)
    await final.prepare(stages=("created", "running", "exited"))
    await final.run()
    assert final.argv() == [
        ["container", "rm", "--force", CID],
        list(INFO_ARGS),
        list(VERSION_ARGS),
    ]
    (before_snapshot, provisional), (after_snapshot, settled) = final.records
    assert (
        before_snapshot == 1
        and provisional["custody_state"] == "provisional"
        and provisional["cleanup_confirmed"]
    )
    assert (
        after_snapshot == len(final.calls) == 3
    )  # Final custody is written after the last Docker call.
    assert settled["custody_state"] == "final" and settled["outcome"] == "passed"
    assert settled["conformance_capture"]["complete"] is True


@pytest.mark.parametrize(
    ("primary", "uncertain", "stages", "expected"),
    [
        pytest.param(
            None, False, ("created", "running"), CaptureError, id="incomplete-capture"
        ),
        pytest.param(
            docker.ResourceOutcomeUnknown("docker_transport_outcome_unknown"),
            True,
            ("created", "running", "exited"),
            None,
            id="uncertain-custody",
        ),
    ],
)
@pytest.mark.asyncio
async def test_incomplete_capture_or_uncertain_custody_never_passes(
    tmp_path, monkeypatch, primary, uncertain, stages, expected
):
    final = Finalization(tmp_path, monkeypatch)
    await final.prepare(stages=stages)
    if expected is None:
        await final.run(
            primary=primary, uncertain=uncertain
        )  # The caller re-raises the primary itself.
    else:
        with pytest.raises(expected, match="incomplete") as raised:
            await final.run(primary=primary, uncertain=uncertain)
        assert raised.value.reasons == ("capture_incomplete",)
    assert (
        final.custody["outcome"] == "failed"
        and final.custody["custody_state"] == "final"
    )
    assert final.custody["cleanup_confirmed"] is not uncertain
    assert final.argv()[-2:] == [list(INFO_ARGS), list(VERSION_ARGS)]


@pytest.mark.asyncio
async def test_cleanup_failures_alone_are_raised_together_without_a_primary(
    tmp_path, monkeypatch
):
    final = Finalization(tmp_path, monkeypatch)
    await final.prepare(stages=("created", "running", "exited"))
    first, second = (
        RuntimeError("owned image cleanup unconfirmed"),
        OSError("custody disk"),
    )
    with pytest.raises(ExceptionGroup) as raised:
        await final.run(steps=(failing(first), failing(second)))
    assert raised.value.exceptions == (first, second)
    assert (
        final.custody["outcome"] == "failed"
        and final.custody["cleanup_confirmed"] is False
    )
    assert final.argv()[-2:] == [list(INFO_ARGS), list(VERSION_ARGS)]


@pytest.mark.asyncio
async def test_cancellation_keeps_its_type_and_carries_the_cleanup_failure(
    tmp_path, monkeypatch
):
    final = Finalization(tmp_path, monkeypatch)
    await final.prepare(stages=("created",), result=False)
    cancelled = asyncio.CancelledError()
    await final.run(
        primary=cancelled,
        steps=(failing(RuntimeError("owned container cleanup unconfirmed")),),
    )
    assert cancelled.__notes__ == [
        "finalization also failed: RuntimeError: owned container cleanup unconfirmed"
    ]
    assert (
        final.custody["outcome"] == "failed"
        and final.custody["failures"]["primary"]["type"] == "CancelledError"
    )


@pytest.mark.asyncio
async def test_a_body_task_left_running_is_joined_before_cleanup():
    started = asyncio.Event()

    async def holding():
        started.set()
        await asyncio.sleep(60)

    task = asyncio.create_task(holding())
    await started.wait()
    await verifier._join_task(task, None)
    assert task.cancelled()


@pytest.mark.asyncio
async def test_a_failed_body_task_is_reported_unless_it_is_the_primary_failure():
    failure = docker.ResourceOutcomeUnknown("docker_transport_outcome_unknown")

    async def holding():
        raise failure

    task = asyncio.create_task(holding())
    await asyncio.wait({task})
    await verifier._join_task(task, failure)
    with pytest.raises(docker.ResourceOutcomeUnknown) as raised:
        await verifier._join_task(task, None)
    assert raised.value is failure


@pytest.mark.asyncio
async def test_custody_write_failure_still_snapshots_and_keeps_primary(
    tmp_path, monkeypatch
):
    final = Finalization(tmp_path, monkeypatch)
    await final.prepare(stages=("created", "running", "exited"))
    primary = RuntimeError("synthetic primary")
    writes = 0
    original_record = final.record

    def fail_first_write():
        nonlocal writes
        writes += 1
        if writes == 1:
            raise OSError("synthetic custody write")
        original_record()

    final.record = fail_first_write
    with pytest.raises(ExceptionGroup) as raised:
        await final.run(primary=primary)
    assert primary in raised.value.exceptions
    assert any(isinstance(error, OSError) for error in raised.value.exceptions)
    assert final.argv()[-2:] == [list(INFO_ARGS), list(VERSION_ARGS)]
    assert final.records[-1][1]["outcome"] == "failed"


@pytest.mark.asyncio
async def test_final_write_failure_does_not_hide_primary(tmp_path, monkeypatch):
    final = Finalization(tmp_path, monkeypatch)
    await final.prepare(stages=("created", "running", "exited"))
    primary = RuntimeError("synthetic primary")
    writes = 0
    original_record = final.record

    def fail_final_write():
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("synthetic final write")
        original_record()

    final.record = fail_final_write
    with pytest.raises(ExceptionGroup) as raised:
        await final.run(primary=primary)
    assert primary in raised.value.exceptions
    assert any(isinstance(error, OSError) for error in raised.value.exceptions)
    assert final.argv()[-2:] == [list(INFO_ARGS), list(VERSION_ARGS)]
    assert final.records[-1][1]["custody_state"] == "provisional"


@pytest.mark.asyncio
async def test_post_write_error_requires_exit_status(tmp_path, monkeypatch):
    """A post-write error leaves an ambiguous artifact, not a successful run."""
    final = Finalization(tmp_path, monkeypatch)
    await final.prepare(stages=("created", "running", "exited"))
    original_record = final.record
    writes = 0

    def write_then_fail():
        nonlocal writes
        writes += 1
        original_record()
        if writes == 2:
            raise OSError("synthetic post-write failure")

    final.record = write_then_fail
    with pytest.raises(OSError, match="synthetic post-write failure"):
        await final.run()
    assert final.records[-1][1]["custody_state"] == "final"
    assert final.records[-1][1]["outcome"] == "passed"


# Custody writes and unknown outcomes, driven through the whole verifier run.


@pytest.mark.parametrize(
    "obstructed",
    [
        pytest.param("build.log", id="build-diagnostics"),
        pytest.param("operation.private.log", id="operation-diagnostics"),
    ],
)
@pytest.mark.asyncio
async def test_an_unknown_outcome_survives_a_failed_diagnostics_write(
    tmp_path, monkeypatch, obstructed
):
    output = tmp_path / "evidence"
    unknown = docker.DockerCommandError(
        "docker_operation_outcome_unknown", diagnostics=b"daemon-diagnostic-marker"
    )

    def obstruct(daemon, arguments):
        if arguments[0] == "build":
            (output / obstructed).mkdir()  # A directory where the diagnostics must go.

    daemon, custody, error = await refused_run(
        monkeypatch,
        output,
        capture=True,
        error=ExceptionGroup,
        build_error=unknown,
        on_call=obstruct,
    )
    assert error.exceptions[0] is unknown
    assert [type(failure) for failure in error.exceptions[1:]] == [
        RuntimeError,
        IsADirectoryError,
    ]
    assert custody["outcome_unknown"] is True and custody["cleanup_confirmed"] is False
    assert custody["outcome"] == "failed" and custody["custody_state"] == "final"
    assert custody["failures"]["primary"]["type"] == "DockerCommandError"
    assert [failure["type"] for failure in custody["failures"]["persistence"]] == [
        "IsADirectoryError"
    ]
    # The build's end was never seen: steps may still land, so nothing it
    # left can be confirmed gone.
    assert custody["build_end_observed"] is False
    assert custody["failures"]["cleanup"] == [
        {
            "type": "RuntimeError",
            "message": "owned image cleanup unconfirmed; see custody.json",
            "cause": None,
        }
    ]
    other = ({"build.log", "operation.private.log"} - {obstructed}).pop()
    assert (output / other).read_bytes() == b"daemon-diagnostic-marker"
    assert "daemon-diagnostic-marker" not in json.dumps(custody)
    assert assert_final_snapshot_is_last(daemon) == ("provisional", False)


@pytest.mark.asyncio
async def test_a_refused_custody_write_after_a_confirmed_release_is_a_persistence_failure(
    tmp_path, monkeypatch
):
    output = tmp_path / "evidence"
    writes = CustodyWrites(monkeypatch)

    def refuse(daemon, arguments):
        if arguments != ["container", "inspect", CID]:
            return
        if daemon.argv().count(arguments) == 1:
            writes.arm()  # Acquisition's last call: the body's lease record is refused.
        elif not daemon.container_present:
            writes.arm()  # Release's confirming call: the record of the release is refused.

    daemon, custody, error = await refused_run(
        monkeypatch,
        output,
        capture=True,
        error=ExceptionGroup,
        refuse_created=False,
        on_call=refuse,
    )
    assert error.exceptions == tuple(writes.refused) and len(writes.refused) == 2
    assert not daemon.container_present and not daemon.image_present
    # The release happened and was confirmed; only its record failed.
    assert custody["cleanup_confirmed"] is True and custody["failures"]["cleanup"] == []
    assert [failure["type"] for failure in custody["failures"]["persistence"]] == [
        "PermissionError"
    ]
    assert custody["failures"]["primary"]["type"] == "PermissionError"
    assert custody["lease"]["state"] == "released" and custody["outcome"] == "failed"
    assert assert_final_snapshot_is_last(daemon) == ("provisional", True)


@pytest.mark.parametrize(
    ("resource", "removal"),
    [
        pytest.param("container", ["container", "rm"], id="container"),
        pytest.param("image", ["image", "rm"], id="image"),
    ],
)
@pytest.mark.asyncio
async def test_a_removal_waits_until_custody_names_what_it_removes(
    tmp_path, monkeypatch, resource, removal
):
    output = tmp_path / "evidence"
    writes = CustodyWrites(monkeypatch)

    def refuse(daemon, arguments):
        if not daemon.refused:
            return  # Not yet cleaning up.
        if resource == "container":
            cleanup_inspect = arguments == [
                "container",
                "inspect",
                "kestrel-visual-" + daemon.owner,
            ]
        else:
            cleanup_inspect = arguments[:2] == ["image", "inspect"] and arguments[
                2
            ].startswith("kestrel-visual-adapter-proof:")
        if cleanup_inspect:
            writes.arm()

    daemon, custody, error = await refused_run(
        monkeypatch, output, capture=True, error=ExceptionGroup, on_call=refuse
    )
    left = error.exceptions[1]
    expected = 3 if resource == "container" else 2
    assert "isolated" in str(error.exceptions[0]) and len(error.exceptions) == expected
    assert type(left) is RuntimeError and left.__cause__ is writes.refused[0]
    assert str(left).startswith(f"owned {resource} left in place")
    assert not any(arguments[:2] == removal for arguments in daemon.argv())
    if resource == "container":
        # The image step forces no container: it refused this one, and left
        # it and the image.
        assert str(error.exceptions[2]) == f"refusing cleanup: container {CID[:12]}: still on an image carrying the run's label; not forced"
        assert daemon.container_present and daemon.image_present
        assert custody["unknown_container_id"] == CID
    else:
        assert daemon.image_present and not daemon.container_present
        assert custody["image_id"] == IMAGE_ID
    assert custody["cleanup_confirmed"] is False
    assert custody["failures"]["cleanup"][0] == {
        "type": "RuntimeError",
        "message": str(left),
        "cause": "PermissionError",
    }
    assert [failure["type"] for failure in custody["failures"]["cleanup"][1:]] == (
        ["RuntimeError"] if resource == "container" else []
    )
    assert custody["failures"]["persistence"] == []
    assert_final_snapshot_is_last(daemon)


@pytest.mark.parametrize(
    ("error", "unknown"),
    [
        pytest.param(docker.ResourceOutcomeUnknown("x"), True, id="unknown-outcome"),
        pytest.param(docker.DockerCommandError("x"), True, id="docker-command"),
        pytest.param(asyncio.CancelledError(), True, id="cancellation"),
        pytest.param(KeyboardInterrupt(), True, id="interrupt"),
        pytest.param(
            ExceptionGroup("g", [RuntimeError("a"), docker.ResourceOutcomeUnknown("x")]),
            True,
            id="group-with-unknown",
        ),
        pytest.param(ExceptionGroup("g", [RuntimeError("a")]), False, id="group-without"),
        pytest.param(RuntimeError("refused"), False, id="definite-failure"),
        pytest.param(PermissionError("custody"), False, id="custody-write"),
    ],
)
def test_which_body_failures_leave_custody_uncertain(error, unknown):
    assert verifier._outcome_unknown(error) is unknown


# Cancellation through the real DockerBoundary.invoke, with only its native step faked.

HOLD_ARGS = ("exec", CID, "python", "-c", "hold the worker slots")


async def within(awaitable, seconds=5):
    """Bound a test's wait, so a regression fails instead of hanging the suite."""
    async with asyncio.timeout(seconds):
        return await awaitable


@pytest.mark.asyncio
async def test_premise_a_cancelled_docker_call_is_reaped_then_raises_the_cancellation(
    monkeypatch,
):
    calls, seen, held = [], [], Held()
    boundary = fixed_replies(monkeypatch, {HOLD_ARGS: held}, calls, native=True)

    async def caller():
        try:
            await boundary.invoke(list(HOLD_ARGS))
        except asyncio.CancelledError as error:
            seen.append(error)
            raise

    call = asyncio.create_task(caller())
    await within(held.started.wait())
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await within(call)
    # The CLI was reaped before the caller saw anything, and the caller sees its
    # own cancellation, caused by the call's unknown outcome.
    assert [arguments for arguments, _ in calls] == [
        list(HOLD_ARGS),
        ["reaped", *HOLD_ARGS],
    ]
    assert isinstance(seen[0].__cause__, docker.ResourceOutcomeUnknown)


@pytest.mark.asyncio
async def test_a_body_docker_call_still_running_is_cancelled_and_reaped_before_cleanup(
    tmp_path, monkeypatch
):
    final = Finalization(tmp_path, monkeypatch)
    held = Held()
    await final.prepare(
        stages=("created", "running", "exited"), native=True, extra={HOLD_ARGS: held}
    )
    holding = asyncio.create_task(final.boundary.invoke(list(HOLD_ARGS)))
    await within(held.started.wait())
    await within(
        final.run(primary=RuntimeError("a check failed while the call ran"), holding=holding)
    )
    assert holding.cancelled()
    assert final.argv() == [
        list(HOLD_ARGS),
        ["reaped", *HOLD_ARGS],
        ["container", "rm", "--force", CID],
        list(INFO_ARGS),
        list(VERSION_ARGS),
    ]
    # Joining a call the verifier itself cancelled is not a cleanup failure.
    assert final.custody["failures"]["cleanup"] == []
    assert final.custody["cleanup_confirmed"] is True
    assert final.custody["outcome"] == "failed"


@pytest.mark.asyncio
async def test_an_interrupted_docker_call_leaves_custody_uncertain_even_after_cleanup(
    tmp_path, monkeypatch
):
    output = tmp_path / "evidence"

    def landed(daemon, arguments):
        # The CLI died, but the daemon finished the build anyway.
        daemon.identity = arguments[arguments.index("--label") + 1].partition("=")[2]
        daemon.tag = arguments[arguments.index("--tag") + 1]
        daemon.image_present = True

    daemon = ScriptedDaemon(
        output, hold_when=lambda arguments: arguments[0] == "build", interrupted_effect=landed
    )
    install_native(monkeypatch, daemon)
    run = asyncio.create_task(verifier.run(output, "/fixture.sock", capture=True))
    await within(daemon.held.started.wait())
    run.cancel()  # As asyncio.run does on the first Ctrl-C.
    with pytest.raises(asyncio.CancelledError):
        await within(run)
    assert [arguments[0] for arguments in daemon.interrupted] == ["build"]
    custody = custody_of(output)
    assert custody["failures"]["primary"] == {
        "type": "CancelledError",
        "message": "",
        "cause": "ResourceOutcomeUnknown",
    }
    # Cleanup removed the image the interrupted build left, and still cannot
    # confirm cleanup: an interrupted call's effect may land after it.
    assert ["image", "rm", custody["image_tag"]] in daemon.argv()
    assert not daemon.image_present
    assert custody["outcome_unknown"] is True and custody["cleanup_confirmed"] is False
    assert custody["custody_state"] == "final" and custody["outcome"] == "failed"
    assert assert_final_snapshot_is_last(daemon) == ("provisional", False)


# Demonstrated limits: an interruption during finalization is not survived.


@pytest.mark.asyncio
async def test_limit_an_interruption_during_cleanup_abandons_the_rest_of_finalization(
    tmp_path, monkeypatch
):
    output = tmp_path / "evidence"
    daemon = ScriptedDaemon(
        output, hold_when=lambda arguments: arguments[:2] == ["container", "rm"]
    )
    install_native(monkeypatch, daemon)
    run = asyncio.create_task(verifier.run(output, "/fixture.sock", capture=True))
    await within(daemon.held.started.wait())
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await within(run)
    # The interrupted removal was reaped, and no Docker call followed it: no
    # image removal and no final snapshot. Both owned resources remain.
    assert daemon.interrupted == [daemon.argv()[-1]]
    assert daemon.argv()[-1][:2] == ["container", "rm"]
    assert daemon.container_present and daemon.image_present
    custody = custody_of(output)
    assert custody["custody_state"] == "provisional" and custody["outcome"] is None
    assert custody["unknown_container_id"] == CID  # Named before the removal began.


@pytest.mark.asyncio
async def test_limit_an_interruption_while_joining_a_body_call_abandons_finalization(
    tmp_path, monkeypatch
):
    final = Finalization(tmp_path, monkeypatch)
    reaping = asyncio.Event()
    held = Held(reaping=reaping)
    await final.prepare(
        stages=("created", "running", "exited"), native=True, extra={HOLD_ARGS: held}
    )
    holding = asyncio.create_task(final.boundary.invoke(list(HOLD_ARGS)))
    try:
        await within(held.started.wait())
        finalizing = asyncio.create_task(
            final.run(primary=RuntimeError("a check failed"), holding=holding)
        )
        await within(held.cancelled.wait())  # The join cancelled the call; its reap is slow.
        finalizing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await within(finalizing)
        assert final.argv() == [list(HOLD_ARGS)]  # No removal, no snapshot.
        assert final.records == [] and final.custody["custody_state"] == "provisional"
    finally:
        # Let the held call finish whatever happened, or the event loop cannot close.
        reaping.set()
        holding.cancel()
        await within(asyncio.wait({holding}))
    assert holding.cancelled()


@pytest.mark.asyncio
async def test_a_lease_release_waits_until_custody_names_the_lease(
    tmp_path, monkeypatch
):
    output = tmp_path / "evidence"
    writes = CustodyWrites(monkeypatch)

    def refuse(daemon, arguments):
        if arguments == ["container", "inspect", CID] and daemon.argv().count(
            arguments
        ) == 1:
            # Acquisition's last call: refuse the body's lease record and the
            # next write, the one that must name the lease before its release.
            writes.arm()
            writes.arm()

    daemon, custody, error = await refused_run(
        monkeypatch,
        output,
        capture=True,
        error=ExceptionGroup,
        refuse_created=False,
        on_call=refuse,
    )
    primary, left = error.exceptions[:2]
    assert primary is writes.refused[0]
    assert type(left) is RuntimeError and left.__cause__ is writes.refused[1]
    assert str(left).startswith("owned container left in place")
    # The release never ran, and the image step forces no container.
    assert daemon.container_present
    assert ["container", "rm", "--force", CID] not in daemon.argv()
    assert str(error.exceptions[2]) == f"refusing cleanup: container {CID[:12]}: still on an image carrying the run's label; not forced"
    assert custody["cleanup_confirmed"] is False
    assert custody["lease"]["state"] != "released"
    assert {"type": "RuntimeError", "message": str(left), "cause": "PermissionError"} in (
        custody["failures"]["cleanup"]
    )
    assert_final_snapshot_is_last(daemon)


def base_group():
    return BaseExceptionGroup(
        "held call",
        [asyncio.CancelledError(), docker.ResourceOutcomeUnknown("x")],
    )


async def ended_with(failure):
    async def body():
        raise failure

    task = asyncio.create_task(body())
    await within(asyncio.wait({task}))
    return task


@pytest.mark.asyncio
async def test_a_joined_task_ending_in_a_non_exception_is_a_cleanup_failure():
    group = base_group()
    with pytest.raises(RuntimeError) as raised:
        await verifier._join_task(await ended_with(group), None)
    assert raised.value.__cause__ is group
    assert "BaseExceptionGroup" in str(raised.value)


@pytest.mark.asyncio
async def test_a_body_call_ending_in_a_base_exception_group_does_not_abandon_finalization(
    tmp_path, monkeypatch
):
    final = Finalization(tmp_path, monkeypatch)
    await final.prepare(stages=("created", "running"))
    group, primary = base_group(), RuntimeError("a check failed")
    with pytest.raises(ExceptionGroup) as raised:
        await final.run(primary=primary, holding=await ended_with(group))
    assert raised.value.exceptions[0] is primary
    assert raised.value.exceptions[1].__cause__ is group
    assert ["container", "rm", "--force", CID] in final.argv()
    assert final.argv()[-2:] == [list(INFO_ARGS), list(VERSION_ARGS)]
    assert final.custody["custody_state"] == "final"
    assert final.custody["cleanup_confirmed"] is False


class FakePeers:
    """The owned network fixture as finalization sees it: a confirmation flag and a close."""

    def __init__(self, events, *, confirmed=False, error=None):
        self.events, self.error = events, error
        self.state = {"cleanup_confirmed": confirmed}

    async def close(self):
        self.events.append("peers")
        if self.error is not None:
            raise self.error
        self.state["cleanup_confirmed"] = True


def logged(events, name):
    async def step():
        events.append(name)

    return step


async def clean_up(events, *, peers, holding=None):
    errors = []
    await within(
        verifier._clean_up(
            errors,
            holding=holding,
            primary=None,
            peers=peers,
            release_container=logged(events, "release"),
            remove_image=logged(events, "image"),
        )
    )
    return errors


@pytest.mark.asyncio
async def test_cleanup_joins_the_body_then_closes_peers_before_the_container_and_image():
    events, started = [], asyncio.Event()

    async def held():
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            events.append("joined")

    holding = asyncio.create_task(held())
    await within(started.wait())
    errors = await clean_up(events, peers=FakePeers(events), holding=holding)
    assert holding.cancelled() and errors == []
    assert events == ["joined", "peers", "release", "image"]


@pytest.mark.asyncio
async def test_a_failed_peer_close_is_a_cleanup_failure_and_later_steps_still_run():
    events = []
    failure = RuntimeError("owned peer network cleanup unconfirmed")
    errors = await clean_up(events, peers=FakePeers(events, error=failure))
    assert errors == [failure]
    assert events == ["peers", "release", "image"]


@pytest.mark.parametrize("confirmed", [None, True], ids=["never-created", "confirmed"])
@pytest.mark.asyncio
async def test_peers_already_confirmed_or_never_created_are_not_closed(confirmed):
    events = []
    peers = None if confirmed is None else FakePeers(events, confirmed=True)
    assert await clean_up(events, peers=peers) == []
    assert events == ["release", "image"]


@pytest.mark.parametrize(
    ("field", "start", "final"),
    [
        pytest.param(
            "SecurityOptions",
            ["name=seccomp,profile=builtin", "name=cgroupns"],
            ["name=seccomp,profile=unconfined", "name=cgroupns"],
            id="security-options",
        ),
        pytest.param("CgroupVersion", "2", "1", id="cgroup-version"),
        pytest.param("CgroupDriver", "cgroupfs", "systemd", id="cgroup-driver"),
        pytest.param(
            "Runtimes",
            {"runc": {"path": "runc"}},
            {"runc": {"path": "runc"}, "fixture": {"path": "fixture"}},
            id="runtimes",
        ),
        pytest.param("LiveRestoreEnabled", True, False, id="live-restore"),
    ],
)
@pytest.mark.asyncio
async def test_a_daemon_whose_isolation_config_changed_is_not_one_unchanged_daemon(
    tmp_path, field, start, final
):
    capture = capture_for(tmp_path / "capture")
    before, _ = daemon_replies({**INFO, field: start}, VERSION)
    await capture.capture_daemon(before, "start")
    after, _ = daemon_replies({**INFO, field: final}, VERSION)
    with pytest.raises(CaptureError, match="changed") as raised:
        await capture.capture_daemon(after, "final")
    assert raised.value.reasons == ("daemon_changed_during_run",)


@pytest.mark.parametrize("refusal", ["relative-socket", "no-docker-cli"])
@pytest.mark.asyncio
async def test_a_run_refused_before_any_docker_operation_leaves_no_provisional_custody(
    tmp_path, monkeypatch, refusal
):
    output = tmp_path / "evidence"
    socket = "/fixture.sock"
    if refusal == "relative-socket":
        socket = "fixture.sock"
    else:
        monkeypatch.setattr(docker.shutil, "which", lambda name: None)
    with pytest.raises(ResourceUnsupported):
        await verifier.run(output, socket)
    assert output.is_dir() and not (output / "custody.json").exists()


def test_an_error_recording_an_unreaped_docker_cli_leaves_custody_uncertain():
    """A retirement debt means a native process (here, the Docker CLI) was never
    reaped and can still act after cleanup, whatever the error's type."""
    error = RuntimeError("reap failed")
    # Set as execution_custody's producers set it; execution_cleanup_debts reads it.
    error._kestrel_native_retirement_debts = ((object(), object()),)
    assert verifier._outcome_unknown(error) is True
    wrapped = RuntimeError("outer")
    wrapped.__cause__ = error
    assert verifier._outcome_unknown(ExceptionGroup("g", [RuntimeError("a"), error]))
    assert verifier._outcome_unknown(wrapped)
    assert not verifier._outcome_unknown(RuntimeError("outer"))


@pytest.mark.asyncio
async def test_custody_names_the_daemon_snapshots_but_keeps_their_facts_private(
    tmp_path, monkeypatch
):
    output = tmp_path / "evidence"
    private = {**INFO, "KernelVersion": "private-kernel-fixture"}
    _, custody, _ = await refused_run(monkeypatch, output, capture=True, info=private)
    snapshots = custody["conformance_capture"]["daemon"]
    assert set(snapshots) == {"start", "final"}
    assert all("identity" not in snapshot for snapshot in snapshots.values())
    assert custody["conformance_capture"]["daemon_unchanged"] is True
    assert "private-kernel-fixture" not in (output / "custody.json").read_text()
    assert "private-kernel-fixture" in (
        output / "conformance" / snapshots["start"]["info"]["file"]
    ).read_text()
