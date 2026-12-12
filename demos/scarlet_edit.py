"""Propose a single recorded scene through the agent's project-bound Scarlet tools."""

import json
import math
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from typing import Protocol

from demos.scarlet_video import ExportedClip, ScarletVideoError, _identifier


class EditorTools(Protocol):
    async def __call__(self, name: str, **kwargs: object) -> str: ...


@dataclass(frozen=True)
class Trim:
    start: float
    end: float

    def __post_init__(self) -> None:
        for edge in (self.start, self.end):
            if type(edge) not in (float, int) or not math.isfinite(edge):
                raise ScarletVideoError("Use finite seconds for both edges of the scene.")
        if not 0 <= self.start < self.end:
            raise ScarletVideoError("Choose a nonempty range inside the recording.")

    def edges(self) -> dict:
        return {"sourceIn": self.start, "sourceOut": self.end}


@dataclass(frozen=True)
class Scene:
    project: str
    media: str
    clip: str
    version: str
    trim: Trim
    based_on: str | None = None

    def __post_init__(self) -> None:
        for value in (self.project, self.media, self.clip, self.version):
            _identifier(value)
        if self.based_on is not None and _identifier(self.based_on) in {"head", self.version}:
            raise ScarletVideoError("A change needs a distinct saved parent version.")
        if self.version == "head":
            raise ScarletVideoError("The scene requires a saved version.")


async def _read(call: EditorTools, name: str, **kwargs: object) -> dict:
    try:
        data = json.loads(await call(name, **kwargs))
    except (TypeError, json.JSONDecodeError) as error:
        raise ScarletVideoError(f"Unreadable Scarlet response for {name}.") from error
    if not isinstance(data, dict):
        raise ScarletVideoError(f"Expected a Scarlet object for {name}.")
    return data


async def _verify(call: EditorTools, scene: Scene) -> None:
    timeline = await _read(call, "timeline_get", version=scene.version, format="full")
    if (timeline.get("projectId"), timeline.get("version")) != (scene.project, scene.version):
        raise ScarletVideoError("Scarlet returned a different project or revision.")
    tracks = timeline.get("tracks")
    # Scarlet provisions empty audio and video tracks alongside the edit.
    if not isinstance(tracks, list) or any(
        not isinstance(track, dict) or not isinstance(track.get("clips"), list) for track in tracks
    ):
        raise ScarletVideoError("Expected Scarlet timeline tracks.")
    active = [track for track in tracks if track["clips"]]
    if len(active) != 1 or active[0].get("kind") != "video":
        raise ScarletVideoError("Expected one active video track for this scene.")
    clips = active[0]["clips"]
    expected = {"id": scene.clip, "mediaId": scene.media, "kind": "media",
                "timelineIn": 0, "volume": 0, **scene.trim.edges()}
    if (len(clips) != 1
            or not isinstance(clips[0], dict) or not expected.items() <= clips[0].items()):
        raise ScarletVideoError("The saved scene does not match the recorded action.")


async def propose_scene(
    call: EditorTools, *, project: str, media: str, clip: str,
    trim: Trim, request: str, reason: str, previous: Scene | None = None,
) -> Scene:
    """Seed a new one-scene project or change the edges of its exact saved clip."""
    for value in (project, media, clip):
        _identifier(value)
    if not request.strip() or not reason.strip():
        raise ScarletVideoError("Supply the producer request and the reason for this edit.")
    info = await _read(call, "project_get")
    if info.get("id") != project:
        raise ScarletVideoError("The mounted editor is bound to a different project.")
    assets = info.get("media")
    if not isinstance(assets, list):
        raise ScarletVideoError("Missing Scarlet project media.")
    matches = [asset for asset in assets if isinstance(asset, dict) and asset.get("id") == media]
    duration = matches[0].get("duration") if len(matches) == 1 else None
    if type(duration) not in (float, int) or not math.isfinite(duration) or trim.end > duration:
        raise ScarletVideoError("The imported recording does not cover this range.")
    options = {}
    if previous is None:
        if info.get("tracks") != []:
            raise ScarletVideoError("Supply the existing scene revision before editing this project.")
        ops = [
            {"op": "addTrack", "track": {"id": "video", "kind": "video", "name": clip, "clips": []}},
            {"op": "addClip", "trackId": "video", "clip": {
                "id": clip, "kind": "media", "mediaId": media, "volume": 0, "timelineIn": 0, **trim.edges(),
            }},
        ]
    else:
        if (previous.project, previous.media, previous.clip) != (project, media, clip) or trim == previous.trim:
            raise ScarletVideoError("A revision must change the timing of the same recorded scene.")
        await _verify(call, previous)
        options["fromVersion"] = previous.version
        ops = [{"op": "updateClip", "clipId": clip, "patch": trim.edges()}]
    saved = await _read(call, "timeline_propose", description=request, reason=reason, ops=ops, **options)
    scene = Scene(project, media, clip, _identifier(saved.get("toVersion")), trim,
                  previous.version if previous else None)
    await _verify(call, scene)
    if previous is not None:
        await _verify(call, previous)
    return scene


def choose_revision(
    previous: Scene, proposal: Scene, preview: ExportedClip, path: Path, *, accept: bool
) -> Scene:
    """Apply an explicit producer decision to the exact preview. Never change Scarlet head."""
    if type(accept) is not bool:
        raise ScarletVideoError("An explicit decision on the preview is required.")
    if ((previous.project, previous.media, previous.clip) != (proposal.project, proposal.media, proposal.clip)
            or proposal.based_on != previous.version or proposal.trim == previous.trim):
        raise ScarletVideoError("Select two distinct versions of the same recorded scene.")
    if (preview.ticket.project_id, preview.ticket.version_id) != (proposal.project, proposal.version):
        raise ScarletVideoError("The preview belongs to a different scene revision.")
    with path.open("rb") as stream:
        if (preview.bytes_written <= 0 or file_digest(stream, "sha256").hexdigest() != preview.sha256
                or stream.tell() != preview.bytes_written):
            raise ScarletVideoError("The preview changed after export.")
    return proposal if accept else previous
