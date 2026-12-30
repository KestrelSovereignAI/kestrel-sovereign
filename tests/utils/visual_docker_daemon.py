"""A scripted Docker daemon for the visual build custody tests.

Images with tags, labels and parents; containers with an image and labels. It
models what Docker 29.10.2's legacy builder was measured to do (see
``scripts/visual_build_custody.py``), and answers only the commands those
tests expect.
"""

import json
from datetime import UTC, datetime, timedelta

from kestrel_sdk.resources import ResourceNotFound

#: The fake daemon's clock starts here and ticks a nanosecond per command.
CLOCK_START = datetime(2026, 12, 28, tzinfo=UTC)
_START_NS = int(CLOCK_START.timestamp()) * 10**9


def rfc3339_nano(nanoseconds, zone=UTC):
    """``nanoseconds`` since the epoch as Docker prints ``SystemTime``: Go's RFC 3339 with nanoseconds.

    Go drops a fraction's trailing zeros, and the point when none is left, and prints the clock's zone, as
    ``Z`` when it is UTC (#4777).
    """
    seconds, fraction = divmod(nanoseconds, 10**9)
    moment = datetime.fromtimestamp(seconds, zone)
    digits = f"{fraction:09d}".rstrip("0")
    offset = moment.strftime("%z")
    printed_zone = "Z" if moment.utcoffset() == timedelta(0) else f"{offset[:3]}:{offset[3:]}"
    return f"{moment:%Y-%m-%dT%H:%M:%S}" + (f".{digits}" if digits else "") + printed_zone


def daemon_time(tick):
    """The fake clock at ``tick``, as the daemon prints it, with its default one nanosecond a tick and UTC."""
    return rfc3339_nano(_START_NS + tick)


def fake_id(name):
    """A full-length image ID that reads as ``name``."""
    return "sha256:" + name.ljust(64, "0")


class Daemon:
    """Images with tags, labels and parents; containers with an image and labels.

    As measured on 29.10.2, listing without ``-a`` hides untagged images.
    """

    def __init__(self):
        self.images = {}
        self.containers = {}
        self.commands = []
        self.before_removal = None
        self.after_removal = None
        self.driver = "overlayfs"
        self.driver_status = [["driver-type", "io.containerd.snapshotter.v1"]]
        # Measured on the classic store: ``image rm`` also prints freed layers as ``Deleted:``.
        self.reported_layers = []
        # What ``build`` commits: untagged steps on ``build_base``, then the
        # labelled, tagged final image, unless ``build_failure`` is raised first.
        self.build_base = None
        self.build_steps = ["built-step"]
        self.build_failure = None
        # The daemon's clock ticks once per command, ``tick_ns`` a tick, and
        # prints in ``zone``. Its events, as
        # ``docker events --format '{{json .}}'`` prints them, keep only the
        # last ``event_buffer`` of every type (measured 256), whatever window
        # is read. ``clock_failure`` and ``events_failure``, when set, are
        # raised by those reads; ``clock_output`` and ``events_output`` replace what they print.
        self.clock = 0
        self.tick_ns = 1
        self.zone = UTC
        self.printed = {}
        self.events = []
        self.event_buffer = 256
        self.clock_failure = None
        self.clock_output = None
        self.events_failure = None
        self.events_output = None

    def containerd(self):
        return dict(self.driver_status).get("driver-type") == "io.containerd.snapshotter.v1"

    def now(self):
        """The daemon's time, in nanoseconds since the epoch."""
        return _START_NS + self.clock * self.tick_ns

    def emit(self, action, image_id, name):
        """An image event at the daemon's current time, as another client's command makes."""
        self.events.append({"Type": "image", "Action": action, "timeNano": self.now(),
                            "Actor": {"ID": image_id, "Attributes": {"name": name}}})
        del self.events[:-self.event_buffer]

    def _events(self, since, until):
        if self.events_failure is not None:
            raise self.events_failure
        if self.events_output is not None:
            return self.events_output
        # Bounded by the times this daemon printed, not by parsing them: the run's parser is what is tested.
        start = 0 if since == "0" else self.printed[since]
        window = [event for event in self.events if start <= event["timeNano"] <= self.printed[until]]
        return "".join(json.dumps(event) + "\n" for event in window).encode()

    def image(self, name, *, tags=(), labels=None, parent=None, history="RUN step", digests=()):
        """An image. ``digests`` alone, with no tag, is how the classic store keeps a base pulled by digest."""
        image_id = fake_id(name)
        self.images[image_id] = {"tags": list(tags), "labels": labels, "parent": parent, "history": history,
                                 "digests": list(digests)}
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

    def _remove_untagged_chain(self, image_id, *, prune):
        """Delete the untagged image, then, when pruning, each untagged parent nothing else references."""
        deleted = []
        # Measured: the prune stops at any reference, a digest included.
        while image_id in self.images and not (self.images[image_id]["tags"] or self.images[image_id]["digests"]):
            if any(other["parent"] == image_id for other in self.images.values()):
                break
            parent = self.images.pop(image_id)["parent"]
            deleted.append(image_id)
            if not prune:
                break
            image_id = parent
        return deleted

    def _build(self, arguments):
        """A legacy build: measured, a failed or killed one leaves its committed steps behind."""
        key, value = arguments[arguments.index("--label") + 1].split("=", 1)
        tag = arguments[arguments.index("--tag") + 1]
        parent = self.build_base
        for step in self.build_steps:
            parent = self.image(step, parent=parent)
        if self.build_failure is not None:
            raise self.build_failure
        self.image("built-final", tags=[tag], labels={key: value}, parent=parent)
        return b"Successfully built\n"

    async def invoke(self, arguments, **_options):
        self.commands.append(list(arguments))
        self.clock += 1
        if arguments == ["info", "--format", "{{.SystemTime}}"]:
            if self.clock_failure is not None:
                raise self.clock_failure
            if self.clock_output is not None:
                return self.clock_output
            printed = rfc3339_nano(self.now(), self.zone)
            self.printed[printed] = self.now()
            return f"{printed}\n".encode()
        if arguments[0] == "events":
            assert arguments[1::2][:3] == ["--since", "--until", "--format"] and arguments[-1] == "{{json .}}"
            return self._events(arguments[2], arguments[4])
        if arguments[0] == "build":
            return self._build(arguments)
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
            return json.dumps([{"Id": image_id, "RepoTags": image["tags"], "RepoDigests": image["digests"],
                                "Parent": image["parent"] or "", "Config": {"Labels": image["labels"]}}]).encode()
        if arguments == ["info", "--format", "{{json .}}"]:
            return json.dumps({"Driver": self.driver, "DriverStatus": self.driver_status}).encode()
        if arguments[:2] == ["image", "history"]:
            return (self.images[arguments[-1]]["history"] + "\n").encode()
        if arguments[:3] == ["container", "rm", "--force"]:
            del self.containers[arguments[3]]
            return b""
        if arguments[:2] == ["image", "rm"]:
            if self.before_removal is not None:
                self.before_removal()
            prune = arguments[2] != "--no-prune"
            reference = arguments[-1]
            image_id = self._resolve(reference)
            if any(self._descends(m["image"], image_id) for m in self.containers.values()):
                raise RuntimeError("conflict: image is being used by a container")
            self.images[image_id]["tags"].remove(reference)
            # Measured (#4770): the untag event names the tag on the containerd
            # store and the image's own ID on the classic store.
            self.emit("untag", image_id, reference if self.containerd() else image_id)
            removed = self._remove_untagged_chain(image_id, prune=prune)
            for gone in removed:
                self.emit("delete", gone, gone)
            deleted = removed + self.reported_layers
            if self.after_removal is not None:
                self.after_removal()
            return "\n".join([f"Untagged: {reference}", *(f"Deleted: {i}" for i in deleted)]).encode() + b"\n"
        raise AssertionError(f"unexpected docker command {arguments}")

    async def inspect(self, container):
        if container not in self.containers:
            raise ResourceNotFound("docker_resource_absent")
        record = self.containers[container]
        return {"Id": container, "Image": record["image"], "Config": {"Labels": record["labels"]}}
