"""Exercise the actual YouTube client against a local resumable-upload endpoint."""

import hashlib
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httplib2
import pytest
from googleapiclient.discovery import build_from_document
from googleapiclient.discovery_cache import get_static_doc
from googleapiclient.errors import ResumableUploadError

from demos.demo_video import (
    _check_audio_review,
    DEMO_CHANNEL_ID, DemoVideoError, load_cut, record_audio_review, upload_private,
)

VIDEO_ID = "testVIDEO01"


@contextmanager
def youtube_endpoint(
    *,
    channel=DEMO_CHANNEL_ID,
    visibility="private",
    status="uploaded",
    post_status=200,
):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _reply(self, response_code, body, **headers):
            data = json.dumps(body).encode()
            self.send_response(response_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            uri = urlsplit(self.path)
            requests.append((self.command, uri.path, parse_qs(uri.query)))
            if uri.path == "/youtube/v3/channels":
                self._reply(200, {"items": [{"id": channel}]})
            elif uri.path == "/youtube/v3/videos":
                self._reply(
                    200,
                    {
                        "items": [
                            {
                                "id": VIDEO_ID,
                                "snippet": {"channelId": channel},
                                "status": {
                                    "privacyStatus": visibility,
                                    "uploadStatus": status,
                                },
                            }
                        ]
                    },
                )
            else:
                self._reply(404, {})

        def do_POST(self):
            uri = urlsplit(self.path)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.command, uri.path, parse_qs(uri.query), body))
            if post_status == 200:
                self._reply(200, {}, Location=origin + "upload-session")
            else:
                self._reply(
                    post_status, {"error": {"message": "Upload start rejected"}}
                )

        def do_PUT(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.command, self.path, body))
            self._reply(201, {"id": VIDEO_ID})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        origin = f"http://127.0.0.1:{server.server_port}/"
        doc = json.loads(get_static_doc("youtube", "v3"))
        doc.update(rootUrl=origin, baseUrl=origin, servicePath="")
        owner = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}
        )
        owner.start()
        try:
            with build_from_document(
                doc, http=httplib2.Http(proxy_info=None, timeout=5)
            ) as youtube:
                yield youtube, requests
        finally:
            server.shutdown()
            owner.join(timeout=3)
            assert not owner.is_alive()


@pytest.fixture
def cut(tmp_path: Path):
    (tmp_path / "frames").mkdir()

    def asset(name, content):
        (tmp_path / name).write_bytes(content)
        return {"file": name, "sha256": hashlib.sha256(content).hexdigest()}

    (tmp_path / "cut.json").write_text(
        json.dumps(
            {
                "version": 1,
                "video": asset("video.mp4", b"reviewed video bytes"),
                "captions": asset("captions.en.srt", b"aligned captions"),
                "frames": [asset("frames/01.png", b"png bytes")],
            }
        )
    )
    _, digest = load_cut(tmp_path)
    (tmp_path / "eye-review.json").write_text(
        json.dumps(
            {
                "cut_sha256": digest,
                "exit_code": 0,
                "report": {
                    "failed": 0,
                    "warnings": 0,
                    "passed": 1,
                    "total_screenshots": 1,
                    "reviews": [
                        {"screenshot_name": "01.png", "overall_status": "pass"}
                    ],
                },
            }
        )
    )
    record_audio_review(tmp_path, "Demo producer", "pass", "Listened to the full MP4 at normal speed; clear names and steps.")
    return tmp_path


def upload(cut, youtube):
    return upload_private(
        cut, youtube, "Kestrel walkthrough", "Description", made_for_kids=False
    )


def test_private_upload_uses_exact_bytes_and_rechecks_without_duplicate(cut):
    with youtube_endpoint() as (youtube, requests):
        url = upload(cut, youtube)
        assert (
            upload(cut, youtube)
            == url
            == f"https://studio.youtube.com/video/{VIDEO_ID}/edit"
        )
    assert [request[0] for request in requests] == [
        "GET",
        "POST",
        "PUT",
        "GET",
        "GET",
        "GET",
    ]
    assert requests[0][2]["mine"] == ["true"]
    _, upload_path, params, body = requests[1]
    assert upload_path == "/upload/youtube/v3/videos"
    assert params["uploadType"] == ["resumable"]
    assert params["notifySubscribers"] == ["false"]
    assert body["status"] == {
        "privacyStatus": "private",
        "selfDeclaredMadeForKids": False,
    }
    assert requests[2] == ("PUT", "/upload-session", (cut / "video.mp4").read_bytes())


def test_refuses_any_other_channel_before_sending_metadata_or_video(cut):
    with (
        youtube_endpoint(channel="another-channel") as (youtube, requests),
        pytest.raises(DemoVideoError, match="existing Kestrel Demo channel"),
    ):
        upload(cut, youtube)
    assert [request[0] for request in requests] == ["GET"]
    assert not (cut / "youtube-upload.json").exists()


@pytest.mark.parametrize("filename", ["video.mp4", "captions.en.srt", "frames/01.png"])
def test_changed_bundle_never_sends_data(cut, filename):
    (cut / filename).write_bytes(b"changed")
    with (
        youtube_endpoint() as (youtube, requests),
        pytest.raises(DemoVideoError, match="Content hash changed"),
    ):
        upload(cut, youtube)
    assert requests == []


def test_clip_scene_requires_every_review_sample_before_upload(cut):
    data = json.loads((cut / "cut.json").read_text())
    data["frames"] = []
    for sample in range(1, 4):
        name = f"frames/01-{sample}.png"
        content = f"sample {sample}".encode()
        (cut / name).write_bytes(content)
        data["frames"].append(
            {"file": name, "sha256": hashlib.sha256(content).hexdigest(),
             "seconds": sample / 3, "scene": 1}
        )
    (cut / "cut.json").write_text(json.dumps(data))
    _, digest = load_cut(cut)
    report = json.loads((cut / "eye-review.json").read_text())
    report["cut_sha256"] = digest
    report["report"].update(
        passed=3, total_screenshots=3,
        reviews=[{"screenshot_name": f"01-{i}.png", "overall_status": "pass"}
                 for i in range(1, 4)],
    )
    (cut / "eye-review.json").write_text(json.dumps(report))
    (cut / "audio-review.json").unlink()
    record_audio_review(cut, "Demo producer", "pass", "Listened to the revised rendered cut.")
    with youtube_endpoint() as (youtube, _):
        assert upload(cut, youtube).endswith(f"/{VIDEO_ID}/edit")
    report["report"]["reviews"].pop()
    (cut / "eye-review.json").write_text(json.dumps(report))
    with youtube_endpoint() as (youtube, requests):
        with pytest.raises(DemoVideoError, match="Eye"):
            upload(cut, youtube)
    assert requests == []


def test_clip_manifest_rejects_missing_temporal_sample(cut):
    data = json.loads((cut / "cut.json").read_text())
    data["frames"] = []
    for sample in (1, 3):
        name = f"frames/01-{sample}.png"
        content = f"sample {sample}".encode()
        (cut / name).write_bytes(content)
        data["frames"].append({
            "file": name, "sha256": hashlib.sha256(content).hexdigest(), "scene": 1,
        })
    (cut / "cut.json").write_text(json.dumps(data))
    with pytest.raises(DemoVideoError, match="complete review sample"):
        load_cut(cut)


def test_audio_review_is_required_for_the_exact_rendered_cut(cut):
    receipt = cut / "audio-review.json"
    receipt.unlink()
    with youtube_endpoint() as (youtube, requests):
        with pytest.raises(DemoVideoError, match="Listen to this rendered MP4"):
            upload(cut, youtube)
    assert requests == []
    record_audio_review(cut, "Demo producer", "fail", "The product name is unclear at 00:14.")
    manifest, digest = load_cut(cut)
    _check_audio_review(cut, manifest, digest, expected_result="fail")
    with youtube_endpoint() as (youtube, requests):
        with pytest.raises(DemoVideoError, match="passing listening review"):
            upload(cut, youtube)
    assert requests == []
    receipt.unlink()
    record_audio_review(cut, "Demo producer", "pass", "Listened to the full corrected MP4.")
    data = json.loads(receipt.read_text())
    data["video_sha256"] = "stale video"
    receipt.write_text(json.dumps(data))
    with youtube_endpoint() as (youtube, requests):
        with pytest.raises(DemoVideoError, match="passing listening review"):
            upload(cut, youtube)
    assert requests == []


def test_audio_review_requires_identity_notes_and_new_receipt(cut):
    receipt = cut / "audio-review.json"
    receipt.unlink()
    with pytest.raises(DemoVideoError, match="reviewer"):
        record_audio_review(cut, "", "pass", "")
    record_audio_review(cut, "Demo producer", "pass", "Listened to the rendered MP4.")
    with pytest.raises(FileExistsError):
        record_audio_review(cut, "Demo producer", "pass", "A second verdict")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("exit_code", 1),
        ("cut_sha256", "different cut"),
        ("report.stopped", True),
        ("report.partial", True),
        ("report.failed", 1),
        ("report.warnings", 1),
        ("report.passed", 0),
        ("report.total_screenshots", 2),
        ("report.reviews", []),
        ("report.reviews", [{"screenshot_name": "01.png", "overall_status": "fail"}]),
        ("report.reviews", [{"screenshot_name": "02.png", "overall_status": "pass"}]),
    ],
)
def test_requires_a_complete_passing_review_for_this_bundle(cut, field, value):
    receipt = cut / "eye-review.json"
    data = json.loads(receipt.read_bytes())
    if field.startswith("report."):
        data["report"][field.removeprefix("report.")] = value
    else:
        data[field] = value
    receipt.write_text(json.dumps(data))
    with (
        youtube_endpoint() as (youtube, requests),
        pytest.raises(DemoVideoError, match="Eye"),
    ):
        upload(cut, youtube)
    assert requests == []


def test_rejected_upload_initiation_can_be_retried(cut):
    with (
        youtube_endpoint(post_status=400) as (youtube, requests),
        pytest.raises(ResumableUploadError),
    ):
        upload(cut, youtube)
    assert [request[0] for request in requests] == ["GET", "POST"]
    assert not (cut / "youtube-upload.json").exists()
    with youtube_endpoint() as (youtube, _):
        assert upload(cut, youtube).endswith(f"/{VIDEO_ID}/edit")


def test_video_id_without_attempt_refuses_to_send_another_video(cut):
    (cut / "youtube-video-id").write_text(VIDEO_ID)
    with (
        youtube_endpoint() as (youtube, requests),
        pytest.raises(DemoVideoError, match="video ID without its upload receipt"),
    ):
        upload(cut, youtube)
    assert requests == []


def test_rejects_invalid_youtube_metadata_before_calling_api(cut):
    with (
        youtube_endpoint() as (youtube, requests),
        pytest.raises(DemoVideoError, match="angle brackets"),
    ):
        upload_private(cut, youtube, "Kestrel <demo>", "", made_for_kids=False)
    assert requests == []


def test_uncertain_upload_attempt_requires_checking_studio(cut):
    (cut / "youtube-upload.json").write_text("{}")
    with (
        youtube_endpoint() as (youtube, requests),
        pytest.raises(DemoVideoError, match="previous upload may have reached YouTube"),
    ):
        upload(cut, youtube)
    assert [request[0] for request in requests] == ["GET"]


@pytest.mark.parametrize(
    ("visibility", "status"), [("unlisted", "uploaded"), ("private", "rejected")]
)
def test_verifies_actual_visibility_and_upload_status_without_resending(
    cut, visibility, status
):
    with youtube_endpoint(visibility=visibility, status=status) as (youtube, requests):
        for _ in range(2):
            with pytest.raises(
                DemoVideoError, match=f"studio.youtube.com/video/{VIDEO_ID}"
            ):
                upload(cut, youtube)
    assert [request[0] for request in requests].count("POST") == 1
    assert [request[0] for request in requests].count("PUT") == 1
