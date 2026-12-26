"""Opt-in, verifier-only Docker conformance evidence capture.

This records what an explicit-socket daemon reported, before any policy check
reads it. It is raw material for a human review of a Docker Engine the
adapters do not yet admit, never an admission decision: nothing here widens a
version gate, normalizes a HostConfig field or changes the bytes a production
adapter receives.

Two kinds of record are kept, each as the daemon's exact bytes:

* ``docker info`` and ``docker version`` before the run creates anything and
  again after its cleanup, as its last Docker operation. The two must show the
  same daemon identity and isolation configuration. Only those two points are
  compared: a change reverted between them, or a restart that changes none of
  the compared facts, is not seen;
* every ``container inspect`` response, made through a boundary the verifier
  attaches, whose content proves it describes the one container this run
  owns (its owner label and deterministic name), at each lifecycle stage the
  run observes. A boundary nobody attaches, such as the driver the provider
  builds inside its own ``inspect``, is not seen.

Apart from those daemon-wide snapshots (which also carry host, registry,
cluster and plugin settings and counts of every container and image), a
response about any other resource is never written. A response that
concerns the owned container but is not provably only that container is
refused without being written. A refusal never reaches the adapter call that
produced the response: the verifier checks ``require_intact`` after
acquisition and ``outstanding_error`` after the final snapshot, so its
ordinary custody record and owned-resource cleanup still run.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from kestrel_sdk.resources import ResourceError

DAEMON_COMMANDS = (("info", ("info", "--format", "{{json .}}")),
                   ("version", ("version", "--format", "{{json .}}")))
DAEMON_PHASES = ("start", "final")
# Daemon facts that must be identical at the start and in the final snapshot:
# its identity, and the configuration that decides container isolation. A
# restart that changes none of these is not detected.
INFO_IDENTITY = ("ID", "ServerVersion", "OSType", "Architecture", "DefaultRuntime", "KernelVersion",
                 "SecurityOptions", "CgroupVersion", "CgroupDriver", "Runtimes", "LiveRestoreEnabled")
SERVER_IDENTITY = ("Version", "ApiVersion", "Components")
REQUIRED_STAGES = ("created", "running", "exited")
_TOKEN = re.compile(r"[a-f0-9]{64}\Z")


class CaptureError(RuntimeError):
    """The run's conformance evidence is incomplete or unproven; it is not evidence."""

    def __init__(self, message: str, reasons=()):
        super().__init__(message)
        self.reasons = tuple(reasons)


def _write_exclusive(path: Path, data: bytes) -> None:
    # O_EXCL also refuses an existing file or link at this path.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(data)


def _labels(item: dict) -> dict:
    config = item.get("Config")
    labels = config.get("Labels") if isinstance(config, dict) else None
    return labels if isinstance(labels, dict) else {}


def proves_owned_container(record, *, label: str, owner: str, name: str) -> bool:
    """The one proof that an inspected container is this run's: owner label, exact name, immutable ID."""
    return (isinstance(record, dict) and _labels(record).get(label) == owner
            and record.get("Name") == "/" + name
            and type(record.get("Id")) is str and _TOKEN.fullmatch(record["Id"]) is not None)


class ConformanceCapture:
    """Raw evidence for one run's owned container and the daemon it ran on."""

    def __init__(self, root: Path, *, label: str, owner: str, name: str):
        if (type(label) is not str or not label or type(owner) is not str or _TOKEN.fullmatch(owner) is None
                or type(name) is not str or not name.endswith(owner)):
            raise CaptureError("capture requires the run's exact owner label and container name")
        root.mkdir(mode=0o700, exist_ok=False)
        self.root, self.label, self.owner, self.name = root, label, owner, name
        self.container_id = None
        self.daemon: dict = {}
        self.observations: list[dict] = []
        self.failures: list[str] = []
        self._phases: list[str] = []
        self._retained: set[str] = set()

    async def capture_daemon(self, invoke, phase: str) -> None:
        """Retain ``docker info``/``docker version`` exactly; refuse an unproven or changed daemon.

        ``start`` comes first, before the run creates anything. ``final`` comes
        after cleanup, whatever happened before it, and compares against the
        start identity when one was proven.
        """
        if phase not in DAEMON_PHASES or phase in self._phases or (phase == "start" and self._phases):
            raise CaptureError("daemon facts are captured once at start, then once after cleanup")
        self._phases.append(phase)
        raw, files = {}, {}
        for kind, arguments in DAEMON_COMMANDS:
            try:
                output = await invoke(list(arguments))
            except ResourceError as error:
                raise self._refuse(f"daemon_{phase}_{kind}_unavailable",
                                   f"daemon {kind} was unavailable at {phase}") from error
            if type(output) is not bytes:
                raise self._refuse(f"daemon_{phase}_{kind}_not_bytes", f"daemon {kind} reply is not raw bytes")
            file = f"daemon-{phase}-{kind}.private.json"
            try:
                _write_exclusive(self.root / file, output)
            except OSError as error:
                raise self._refuse(f"daemon_{phase}_{kind}_not_retained",
                                   f"daemon {kind} reply could not be retained") from error
            raw[kind] = output
            files[kind] = {"file": file, "sha256": hashlib.sha256(output).hexdigest()}
        try:
            info, version = json.loads(raw["info"]), json.loads(raw["version"])
        except ValueError:
            info = version = None
        server = version.get("Server") if isinstance(version, dict) else None
        if (not isinstance(info, dict) or not isinstance(server, dict)
                or any(type(info.get(key)) is not str or not info[key] for key in ("ID", "ServerVersion"))
                or server.get("Version") != info["ServerVersion"]):
            self.daemon[phase] = {**files, "identity": None}
            raise self._refuse(f"daemon_{phase}_facts_unproven", f"daemon facts at {phase} do not identify one daemon")
        identity = {"info": {key: info.get(key) for key in INFO_IDENTITY},
                    "server": {key: server.get(key) for key in SERVER_IDENTITY}}
        self.daemon[phase] = {**files, "identity": identity}
        start = self.daemon.get("start", {}).get("identity")
        if phase == "final" and start is not None and identity != start:
            raise self._refuse("daemon_changed_during_run",
                               "the daemon changed between the start of the run and its final snapshot")

    def attach(self, boundary, source: str) -> None:
        """Observe ``boundary.invoke`` replies without altering them or the call."""
        original = boundary.invoke
        if getattr(original, "__self__", None) is not boundary or type(source) is not str or not source:
            raise CaptureError("capture attaches once, by name, to an unwrapped Docker boundary")

        async def invoke(arguments, **options):
            output = await original(arguments, **options)
            self._observe(source, arguments, output)
            return output

        boundary.invoke = invoke

    def _observe(self, source: str, arguments, output) -> None:
        if list(arguments[:2]) != ["container", "inspect"]:
            return
        target = arguments[-1]
        targeted = target == self.name or (self.container_id is not None and target == self.container_id)
        try:
            items = json.loads(output) if type(output) is bytes else None
        except ValueError:
            items = None
        if not isinstance(items, list):
            if targeted:
                self._fail("owned_inspection_unparseable")
            return
        owned = [item for item in items if isinstance(item, dict) and _labels(item).get(self.label) == self.owner]
        if not owned and not targeted:
            return  # Another resource: nothing about it is written or summarized.
        # From here the reply concerns this run's container. Its bytes are
        # written only when they are provably that container and nothing else.
        if len(items) != 1 or len(owned) != 1:
            self._fail("owned_inspection_not_exclusive")
            return
        record = owned[0]
        if not proves_owned_container(record, label=self.label, owner=self.owner, name=self.name):
            self._fail("owned_inspection_identity_unproven")
            return
        container_id = record["Id"]
        if self.container_id is not None and container_id != self.container_id:
            self._fail("owned_container_identity_changed")
            return
        self.container_id = container_id
        digest = hashlib.sha256(output).hexdigest()
        file = "container-" + digest + ".json"
        if digest not in self._retained:
            try:
                _write_exclusive(self.root / file, output)
            except OSError:
                self._fail("owned_inspection_not_retained")
                return
            self._retained.add(digest)
        state = record.get("State")
        stage = state.get("Status") if isinstance(state, dict) else None
        host = record.get("HostConfig")
        self.observations.append({
            "sequence": len(self.observations) + 1, "source": source,
            "target": "name" if target == self.name else "id" if target == container_id else "other",
            "stage": stage if type(stage) is str else None, "sha256": digest, "file": file})
        if (type(stage) is not str or not isinstance(record.get("Config"), dict)
                or not isinstance(host, dict) or not isinstance(host.get("SecurityOpt"), list)):
            self._fail("owned_inspection_incomplete")

    def _fail(self, reason: str) -> None:
        self.failures.append(reason)

    def _refuse(self, reason: str, message: str) -> CaptureError:
        self._fail(reason)
        return CaptureError(f"{message} ({reason})", (reason,))

    def _missing_stages(self) -> list[str]:
        seen = {observation["stage"] for observation in self.observations}
        return [stage for stage in REQUIRED_STAGES if stage not in seen]

    def complete(self) -> bool:
        return (not self.failures and not self._missing_stages()
                and all(self.daemon.get(phase, {}).get("identity") for phase in DAEMON_PHASES))

    def require_intact(self) -> None:
        if self.failures:
            raise CaptureError("conformance capture refused: " + ", ".join(self.failures), self.failures)

    def outstanding_error(self, raised) -> CaptureError | None:
        """The capture failure that no error in ``raised`` reports yet, if any.

        Refusals are always reported. Incompleteness is reported only when
        nothing else already ended the run: a run stopped early is necessarily
        incomplete, and its summary says so.
        """
        reported = {reason for error in raised if isinstance(error, CaptureError) for reason in error.reasons}
        unreported = [reason for reason in self.failures if reason not in reported]
        if unreported:
            return CaptureError("conformance capture refused: " + ", ".join(unreported), unreported)
        if not self.complete() and all(error is None for error in raised):
            identities = {phase: bool(self.daemon.get(phase, {}).get("identity")) for phase in DAEMON_PHASES}
            return CaptureError(f"conformance capture incomplete: stages missing {self._missing_stages()}, "
                                f"daemon identities {identities}", ("capture_incomplete",))
        return None

    def daemon_unchanged(self) -> bool:
        """Whether the final snapshot proved the same daemon identity and isolation configuration as the start.

        Two points are compared, so a change that is reverted between them is not seen.
        """
        start = self.daemon.get("start", {}).get("identity")
        final = self.daemon.get("final", {}).get("identity")
        return start is not None and final == start

    def summary(self) -> dict:
        # The daemon facts stay in the .private.json snapshots; custody names those files.
        daemon = {phase: {key: value for key, value in entry.items() if key != "identity"}
                  for phase, entry in self.daemon.items()}
        return {"scope": "raw explicit-socket daemon evidence for review; not a conformance verdict",
                "owner": self.owner, "container_name": self.name, "container_id": self.container_id,
                "daemon": daemon, "daemon_unchanged": self.daemon_unchanged(),
                "daemon_phases_attempted": list(self._phases),
                "observations": list(self.observations),
                "stages": sorted({o["stage"] for o in self.observations if o["stage"]}),
                "required_stages": list(REQUIRED_STAGES), "failures": list(self.failures),
                "complete": self.complete()}
