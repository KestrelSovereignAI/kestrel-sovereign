"""Check the Scarlet adapter's HTTP and file boundaries over loopback."""

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from demos.scarlet_video import RenderTicket, ScarletVideo, ScarletVideoError

PROJECT = "prj_walkthrough"
VERSION = "v_saved"
RENDER = "rnd_export"
FOOTAGE = b"test clip bytes"
EXPORT = b"test exported bytes"
PROJECT_ROUTE = f"/api/projects/{PROJECT}"
STATUS_ROUTE = f"{PROJECT_ROUTE}/renders/{RENDER}"
FILE_ROUTE = f"/api/renders/{RENDER}/file"


@pytest.mark.parametrize("invalid", ["not-an-owner", "0123456789abcdef0123456789abcdef", 3])
def test_invalid_owner_cannot_be_used_in_ticket(invalid):
    with pytest.raises(ScarletVideoError, match="owner UUID"):
        RenderTicket(PROJECT, VERSION, RENDER, invalid)


async def test_invalid_owner_rejected_before_dispatch(editor_endpoint):
    origin, domain = editor_endpoint
    async with ScarletVideo.connect(origin, "test-token") as editor:
        with pytest.raises(ScarletVideoError, match="owner UUID"):
            await editor.request_export(PROJECT, VERSION, owner="invalid")
    assert not domain["requests"]


@pytest.fixture
def editor_endpoint():
    domain = {
        "requests": [],
        "states": ["running", "done"],
        "status_fields": {},
        "export": EXPORT,
        "export_type": "video/mp4",
        "truncate": False,
        "redirect": False,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _reply(self, status, content, *, kind="application/json", truncate=False):
            body = json.dumps(content).encode() if isinstance(content, dict) else content
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:-1] if truncate else body)

        def _render(self, state, **fields):
            return {"render": {"projectId": PROJECT, "version": VERSION, "id": RENDER,
                               "kind": "export", "quality": "delivery", "state": state, **fields}}

        def _request(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            domain["requests"].append((self.command, self.path, body))
            if self.headers.get("Authorization") != "Bearer test-token":
                self._reply(401, {})
                return None
            return body

        def do_POST(self):
            if self._request() is None:
                return
            if self.path == "/api/projects":
                self._reply(201, {"project": {"id": PROJECT}})
            elif self.path == f"{PROJECT_ROUTE}/media":
                self._reply(201, {"media": {"id": "med_recording"}})
            elif self.path == f"{PROJECT_ROUTE}/renders":
                self._reply(201, self._render("queued"))
            else:
                self._reply(404, {})

        def do_GET(self):
            if self._request() is None:
                return
            if self.path == STATUS_ROUTE:
                states = domain["states"]
                state = states.pop(0) if len(states) > 1 else states[0]
                self._reply(200, self._render(state, **domain["status_fields"]))
            elif self.path == FILE_ROUTE and domain["redirect"]:
                self.send_response(307)
                self.send_header("Location", "/different-file")
                self.end_headers()
            elif self.path == FILE_ROUTE:
                self._reply(200, domain["export"], kind=domain["export_type"], truncate=domain["truncate"])
            else:
                self._reply(404, {})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        owner = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        owner.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", domain
        finally:
            server.shutdown()
            owner.join(timeout=3)
            assert not owner.is_alive()


async def test_import_rejects_unverified_footage_before_contacting_scarlet(editor_endpoint, tmp_path):
    origin, domain = editor_endpoint
    source = tmp_path / "original.mp4"
    original = hashlib.sha256(FOOTAGE).hexdigest()
    source.write_bytes(FOOTAGE + b"another take")
    async with ScarletVideo.connect(origin, "test-token") as editor:
        with pytest.raises(ScarletVideoError, match="SHA-256"):
            await editor.import_clip(PROJECT, source, expected_sha256="")
        with pytest.raises(ScarletVideoError, match="differs"):
            await editor.import_clip(PROJECT, source, expected_sha256=original)
        source.write_bytes(b"")
        with pytest.raises(ScarletVideoError, match="empty"):
            await editor.import_clip(PROJECT, source, expected_sha256=hashlib.sha256(b"").hexdigest())
        source.unlink()
        with pytest.raises(FileNotFoundError):
            await editor.import_clip(PROJECT, source, expected_sha256=original)
    assert not domain["requests"]


async def test_export_follows_pinned_revision_without_queuing_it_again(editor_endpoint, tmp_path):
    origin, domain = editor_endpoint
    source = tmp_path / "original.mp4"
    source.write_bytes(FOOTAGE)
    destination = tmp_path / "scene.mp4"

    async with ScarletVideo.connect(origin, "test-token") as editor:
        assert await editor.create_project("Walkthrough", width=1440, height=900, fps=30) == PROJECT
        digest = hashlib.sha256(FOOTAGE).hexdigest()
        assert await editor.import_clip(PROJECT, source, expected_sha256=digest) == "med_recording"
        with pytest.raises(ScarletVideoError, match="saved Scarlet version"):
            await editor.request_export(PROJECT, "head")
        ticket = await editor.request_export(PROJECT, VERSION)
        rendered = await editor.download_export(ticket, destination, timeout=2)
        with pytest.raises(FileExistsError):
            await editor.download_export(ticket, destination, timeout=2)

    assert rendered.ticket == RenderTicket(PROJECT, VERSION, RENDER)
    assert rendered.sha256 == hashlib.sha256(EXPORT).hexdigest()
    assert rendered.bytes_written == len(EXPORT)
    assert destination.read_bytes() == EXPORT
    requests = domain["requests"]
    assert [(method, path) for method, path, _ in requests] == [
        ("POST", "/api/projects"), ("POST", f"{PROJECT_ROUTE}/media"),
        ("POST", f"{PROJECT_ROUTE}/renders"), ("GET", STATUS_ROUTE),
        ("GET", STATUS_ROUTE), ("GET", FILE_ROUTE),
    ]
    assert json.loads(requests[0][2])["settings"] == {"width": 1440, "height": 900, "fps": 30}
    assert FOOTAGE in requests[1][2]
    assert json.loads(requests[2][2]) == {"kind": "export", "quality": "delivery", "version": VERSION}


@pytest.mark.parametrize(
    ("state", "fields", "message"),
    [
        ("done", {"version": "v_other"}, "different project or revision"),
        ("done", {"projectId": "prj_other"}, "different project or revision"),
        ("done", {"id": "rnd_other"}, "different project or revision"),
        ("done", {"quality": "preview"}, "different project or revision"),
        ("failed", {}, "did not complete"),
    ],
)
async def test_wrong_or_failed_render_never_requests_file(editor_endpoint, tmp_path, state, fields, message):
    origin, domain = editor_endpoint
    domain.update(states=[state], status_fields=fields)
    destination = tmp_path / "scene.mp4"
    async with ScarletVideo.connect(origin, "test-token") as editor:
        with pytest.raises(ScarletVideoError, match=message):
            await editor.download_export(RenderTicket(PROJECT, VERSION, RENDER), destination, timeout=2)
    assert not destination.exists()
    assert [path for _, path, _ in domain["requests"]] == [STATUS_ROUTE]


@pytest.mark.parametrize(("changes", "message"), [
    ({"redirect": True}, "HTTP 307"),
    ({"export": b""}, "empty render"),
    ({"export_type": "application/json"}, "did not return an MP4"),
])
async def test_bad_download_does_not_publish_bytes(editor_endpoint, tmp_path, changes, message):
    origin, domain = editor_endpoint
    domain.update(states=["done"], **changes)
    async with ScarletVideo.connect(origin, "test-token") as editor:
        with pytest.raises(ScarletVideoError, match=message):
            await editor.download_export(RenderTicket(PROJECT, VERSION, RENDER), tmp_path / "scene.mp4", timeout=2)
    assert not list(tmp_path.iterdir())
    assert [path for _, path, _ in domain["requests"]] == [STATUS_ROUTE, FILE_ROUTE]


async def test_interrupted_export_can_resume_without_publishing_partial_file(editor_endpoint, tmp_path):
    origin, domain = editor_endpoint
    domain.update(states=["done"], truncate=True)
    destination = tmp_path / "scene.mp4"
    ticket = RenderTicket(PROJECT, VERSION, RENDER)
    async with ScarletVideo.connect(origin, "test-token") as editor:
        with pytest.raises(httpx.RemoteProtocolError):
            await editor.download_export(ticket, destination, timeout=2)
        assert not list(tmp_path.iterdir())
        domain["truncate"] = False
        await editor.download_export(ticket, destination, timeout=2)
    assert destination.read_bytes() == EXPORT
    assert all(method == "GET" for method, _, _ in domain["requests"])


@pytest.mark.parametrize("origin", [
    "http://example.org:1234", "http://127.0.0.1:1234/other", "http://127.0.0.1:1234/#part",
    "http://access@127.0.0.1:1234", "http://127.0.0.1", "http://127.0.0.1:invalid",
])
async def test_token_requires_a_loopback_origin(origin):
    with pytest.raises(ScarletVideoError, match="loopback"):
        async with ScarletVideo.connect(origin, "test-token"):
            pytest.fail("An unsafe origin was accepted.")
