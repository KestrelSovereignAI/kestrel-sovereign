"""Transport for importing and exporting footage with an isolated Scarlet engine."""

import asyncio
import hashlib
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from uuid import UUID

import httpx


class ScarletVideoError(RuntimeError):
    """Scarlet could not confirm the requested video operation."""


def _identifier(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value):
        raise ScarletVideoError("Scarlet requires an exact project, media, version, or render ID.")
    return value


def validate_revision(project_id: str, version_id: str) -> None:
    """Validate a stage target before claiming an attempt or sending any request."""
    _identifier(project_id)
    if _identifier(version_id) == "head":
        raise ScarletVideoError("Use the saved Scarlet version ID to export a cut.")


def _object(response: httpx.Response, key: str) -> dict:
    _require_success(response)
    try:
        payload = response.json()
        value = payload[key]
    except (TypeError, ValueError, KeyError) as error:
        raise ScarletVideoError(f"Scarlet returned no valid {key} record.") from error
    if not isinstance(value, dict):
        raise ScarletVideoError(f"Scarlet returned no valid {key} record.")
    return value


def _require_success(response: httpx.Response) -> None:
    if not response.is_success:
        raise ScarletVideoError(f"Scarlet returned HTTP {response.status_code}.")


@dataclass(frozen=True)
class RenderTicket:
    project_id: str
    version_id: str
    render_id: str
    owner: str | None = None

    def __post_init__(self) -> None:
        validate_revision(self.project_id, self.version_id)
        _identifier(self.render_id)
        if self.owner is not None:
            message = "A retained export requires a canonical owner UUID."
            if not isinstance(self.owner, str):
                raise ScarletVideoError(message)
            try:
                parsed = UUID(self.owner)
            except ValueError as error:
                raise ScarletVideoError(message) from error
            if str(parsed) != self.owner:
                raise ScarletVideoError(message)

    @property
    def status_path(self) -> str:
        return f"/api/projects/{self.project_id}/renders/{self.render_id}"

    def check(self, render: dict) -> None:
        if (render.get("projectId"), render.get("version"), render.get("id")) != (
            self.project_id, self.version_id, self.render_id
        ) or render.get("kind") != "export" or render.get("quality") != "delivery":
            raise ScarletVideoError("Scarlet returned a render for a different project or revision.")
        if self.owner is not None:
            saved = render.get("export")
            if not isinstance(saved, dict) or saved.get("owner") != self.owner:
                raise ScarletVideoError("Scarlet did not confirm this attempt's export owner. Reconcile the render.")


@dataclass(frozen=True)
class ExportedClip:
    ticket: RenderTicket
    sha256: str
    bytes_written: int


def _stage_recording(source: Path, snapshot: Path, expected_sha256: str) -> None:
    """Send only the exact bytes admitted by the recording receipt."""
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", expected_sha256):
        raise ScarletVideoError("Supply the SHA-256 from the approved recording receipt.")
    digest = hashlib.sha256()
    with source.open("rb") as recording, snapshot.open("xb") as staged:
        while chunk := recording.read(1024 * 1024):
            staged.write(chunk)
            digest.update(chunk)
        if not staged.tell() or digest.hexdigest() != expected_sha256:
            raise ScarletVideoError("The source clip is empty or differs from the recording receipt.")


class ScarletVideo:
    """Use the engine's HTTP interfaces for inputs and saved render outputs.

    Timeline decisions and mutations belong to the editor's MCP tools.
    """

    def __init__(self, client: httpx.AsyncClient):
        self._client = client

    @classmethod
    @asynccontextmanager
    async def connect(cls, origin: str, token: str):
        try:
            url = urlsplit(origin)
            port = url.port
        except ValueError as error:
            raise ScarletVideoError("Set the Scarlet engine origin to a loopback address and port.") from error
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"}
                or not port or url.username is not None or url.password is not None
                or url.path not in {"", "/"} or url.query or url.fragment):
            raise ScarletVideoError("Set the Scarlet engine origin to a loopback address and port.")
        if not token or token != token.strip() or any(char.isspace() for char in token):
            raise ScarletVideoError("Read the Scarlet engine access token from its private file.")
        async with httpx.AsyncClient(
            base_url=origin, headers={"Authorization": f"Bearer {token}"},
            trust_env=False, follow_redirects=False, timeout=30,
        ) as client:
            yield cls(client)

    async def create_project(self, name: str, *, width: int, height: int, fps: int) -> str:
        response = await self._client.post("/api/projects", json={
            "name": name, "settings": {"width": width, "height": height, "fps": fps},
        })
        return _identifier(_object(response, "project").get("id"))

    async def import_clip(self, project_id: str, source: Path, *, expected_sha256: str) -> str:
        endpoint = f"/api/projects/{_identifier(project_id)}/media"
        # A retake can replace the input while HTTPX is streaming the upload.
        # Stage privately so no unverified bytes reach the project.
        with TemporaryDirectory(prefix=".scarlet-source-") as directory:
            snapshot = Path(directory) / "recording"
            await asyncio.to_thread(_stage_recording, source, snapshot, expected_sha256)
            with snapshot.open("rb") as media:
                response = await self._client.post(endpoint, files={"file": (source.name, media)})
        return _identifier(_object(response, "media").get("id"))

    async def request_export(
        self, project_id: str, version_id: str, *, owner: UUID | None = None
    ) -> RenderTicket:
        validate_revision(project_id, version_id)
        if owner is not None and not isinstance(owner, UUID):
            raise ScarletVideoError("A retained export requires a canonical owner UUID.")
        request: dict[str, object] = {"kind": "export", "quality": "delivery", "version": version_id}
        if owner is not None:
            request["owner"] = str(owner)
            request["export"] = {"name": f"{owner}.mp4", "ticket": 1}
        response = await self._client.post(f"/api/projects/{project_id}/renders", json=request)
        render = _object(response, "render")
        ticket = RenderTicket(project_id, version_id, _identifier(render.get("id")), str(owner) if owner else None)
        ticket.check(render)
        return ticket

    async def release_export(self, ticket: RenderTicket) -> None:
        """Drop only this attempt's hold after the producer records the verified artifact."""
        if ticket.owner is None:
            raise ScarletVideoError("This render has no export owner.")
        render = _object(await self._client.get(ticket.status_path), "render")
        ticket.check(render)
        if render.get("state") != "done":
            raise ScarletVideoError("Cannot release an unfinished export.")
        response = await self._client.delete(f"/api/renders/{ticket.render_id}/owners/{ticket.owner}")
        _require_success(response)

    async def download_export(self, ticket: RenderTicket, destination: Path, *, timeout: float) -> ExportedClip:
        """Resume a known render by ID. A failed download publishes no file."""
        if destination.exists():
            raise FileExistsError(destination)
        async with asyncio.timeout(timeout):
            while True:
                render = _object(await self._client.get(ticket.status_path), "render")
                ticket.check(render)
                state = render.get("state")
                if state == "done":
                    break
                if state not in {"queued", "running"}:
                    raise ScarletVideoError("Scarlet did not complete the requested render.")
                await asyncio.sleep(0.25)

            # The file endpoint takes a render ID. Its project and revision
            # were confirmed against the project-scoped status endpoint.
            path = f"/api/renders/{_identifier(ticket.render_id)}/file"
            async with self._client.stream("GET", path) as response:
                _require_success(response)
                if response.headers.get("content-type", "").split(";", 1)[0] != "video/mp4":
                    raise ScarletVideoError("Scarlet did not return an MP4 export.")
                return await _save_clip(response, ticket, destination)


async def _save_clip(response: httpx.Response, ticket: RenderTicket, destination: Path) -> ExportedClip:
    digest = hashlib.sha256()
    size = 0
    with TemporaryDirectory(dir=destination.parent, prefix=".scarlet-") as staging:
        provisional = Path(staging) / "export.mp4"
        with provisional.open("xb") as partial:
            async for chunk in response.aiter_bytes():
                partial.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            partial.flush()
            os.fsync(partial.fileno())
        if not size:
            raise ScarletVideoError("Scarlet returned an empty render.")
        os.link(provisional, destination)
    return ExportedClip(ticket, digest.hexdigest(), size)
