# /// script
# requires-python = ">=3.11"
# dependencies = ["google-api-python-client>=2", "google-auth-oauthlib>=1"]
# ///
"""Review a Flight cut with Eye and upload it privately to Kestrel Demo."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

# The immutable ID of the demo channel. Channel names can change or be duplicated.
DEMO_CHANNEL_ID = "UCzFKggN55ngEwPRjFrzkP6w"
SCOPES = (
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/youtube.upload",
)


class DemoVideoError(ValueError):
    """The cut, review, or YouTube response could not be verified."""


def _object(data: bytes) -> dict[str, Any]:
    value = json.loads(data)
    if not isinstance(value, dict):
        raise DemoVideoError("Expected a JSON object.")
    return value


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _asset(root: Path, entry: dict, name: str) -> Path:
    path = root / name
    if entry.get("file") != name or not path.resolve().is_relative_to(root):
        raise DemoVideoError(f"Unexpected asset path for {name}.")
    if _digest(path) != entry.get("sha256"):
        raise DemoVideoError(f"Content hash changed for {name}.")
    return path


def load_cut(directory: Path) -> tuple[dict, str]:
    data = (directory / "cut.json").read_bytes()
    cut = _object(data)
    if cut.get("version") != 1:
        raise DemoVideoError("Expected a Flight version 1 cut.")
    if not isinstance(cut.get("frames"), list) or not cut["frames"]:
        raise DemoVideoError("The cut has no rendered review frames.")
    for entry, name in (
        (cut.get("video"), "video.mp4"),
        (cut.get("captions"), "captions.en.srt"),
    ):
        if not isinstance(entry, dict):
            raise DemoVideoError(f"The cut has no {name} entry.")
        _asset(directory, entry, name)
    names = set()
    scenes: dict[int, list[str]] = {}
    for index, entry in enumerate(cut["frames"], start=1):
        if not isinstance(entry, dict):
            raise DemoVideoError(f"Invalid review frame {index}.")
        name = entry.get("file")
        if not isinstance(name, str):
            raise DemoVideoError(f"Invalid review frame name for frame {index}.")
        if "scene" in entry:
            match = re.fullmatch(r"frames/(\d{2,})(?:-([1-3]))?\.png", name or "")
            if not match or entry["scene"] != int(match.group(1)):
                raise DemoVideoError(f"Invalid review frame name for scene {index}.")
            scenes.setdefault(entry["scene"], []).append(name)
        elif name != f"frames/{index:02d}.png":
            raise DemoVideoError(f"Invalid review frame name for frame {index}.")
        if name in names:
            raise DemoVideoError(f"Duplicate review frame {name}.")
        names.add(name)
        _asset(directory, entry, name)
    if scenes:
        if any("scene" not in frame for frame in cut["frames"]):
            raise DemoVideoError("The cut mixes legacy and scene-indexed review frames.")
        if sorted(scenes) != list(range(1, len(scenes) + 1)):
            raise DemoVideoError("The cut has missing rendered scenes.")
        for scene, files in scenes.items():
            prefix = f"frames/{scene:02d}"
            if files not in ([f"{prefix}.png"], [f"{prefix}-{sample}.png" for sample in range(1, 4)]):
                raise DemoVideoError(f"The cut lacks a complete review sample for scene {scene}.")
    return cut, hashlib.sha256(data).hexdigest()


def _check_eye_report(report: dict, expected: list[str]) -> None:
    reviews = report.get("reviews")
    if (
        not isinstance(reviews, list)
        or any(not isinstance(review, dict) for review in reviews)
        or report.get("stopped")
        or report.get("partial")
        or report.get("failed") != 0
        or report.get("warnings") != 0
        or report.get("passed") != len(expected)
        or report.get("total_screenshots") != len(expected)
        or any(review.get("overall_status") != "pass" for review in reviews)
        or sorted(str(review.get("screenshot_name")) for review in reviews)
        != sorted(expected)
    ):
        raise DemoVideoError("Eye must pass every rendered frame before upload.")


def _frame_names(cut: dict) -> list[str]:
    return [Path(frame["file"]).name for frame in cut["frames"]]


def review_cut(directory: Path, config: Path) -> Path:
    cut, cut_hash = load_cut(directory)
    receipt = directory / "eye-review.json"
    receipt.unlink(missing_ok=True)
    names = _frame_names(cut)
    with TemporaryDirectory(prefix="kestrel-eye-cut-") as temporary:
        frames = Path(temporary)
        for asset, name in zip(cut["frames"], names, strict=True):
            target = frames / name
            shutil.copyfile(directory / asset["file"], target)
            if _digest(target) != asset["sha256"]:
                raise DemoVideoError(f"Review frame changed while copying {name}.")
        result = subprocess.run(
            [
                "kestrel-eye",
                "review",
                "--config",
                str(config),
                "--screenshot-dir",
                str(frames),
            ],
            check=False,
        )
        report_path = frames / "review.json"
        if not report_path.is_file():
            raise DemoVideoError(
                f"Eye ended with exit code {result.returncode} and no review report."
            )
        report = _object(report_path.read_bytes())
    receipt.write_text(
        json.dumps(
            {
                "cut_sha256": cut_hash,
                "exit_code": result.returncode,
                "report": report,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise DemoVideoError(
            f"Eye ended with exit code {result.returncode}. See {receipt}."
        )
    _check_eye_report(report, names)
    return receipt


def record_audio_review(directory: Path, reviewer: str, result: str, notes: str) -> Path:
    """Record a listening verdict against the exact rendered cut."""
    cut, cut_hash = load_cut(directory)
    if not reviewer.strip() or not notes.strip() or result not in {"pass", "fail"}:
        raise DemoVideoError("Give a reviewer, a pass/fail result, and listening notes.")
    receipt = directory / "audio-review.json"
    with receipt.open("x", encoding="utf-8") as output:
        json.dump(
            {
                "cut_sha256": cut_hash,
                "video_sha256": cut["video"]["sha256"],
                "captions_sha256": cut["captions"]["sha256"],
                "reviewer": reviewer.strip(),
                "result": result,
                "notes": notes.strip(),
            },
            output,
            indent=2,
        )
        output.write("\n")
    return receipt


def _check_audio_review(
    directory: Path, cut: dict, cut_hash: str, *, expected_result: str = "pass"
) -> None:
    if expected_result not in {"pass", "fail"}:
        raise DemoVideoError("Use an explicit pass or fail audio verdict.")
    receipt_path = directory / "audio-review.json"
    if not receipt_path.is_file():
        raise DemoVideoError("Listen to this rendered MP4 and record its audio review before upload.")
    receipt = _object(receipt_path.read_bytes())
    if (
        receipt.get("cut_sha256") != cut_hash
        or receipt.get("video_sha256") != cut["video"]["sha256"]
        or receipt.get("captions_sha256") != cut["captions"]["sha256"]
        or receipt.get("result") != expected_result
        or not isinstance(receipt.get("reviewer"), str)
        or not receipt["reviewer"].strip()
        or not isinstance(receipt.get("notes"), str)
        or not receipt["notes"].strip()
    ):
        verdict = "A passing" if expected_result == "pass" else "A failed"
        raise DemoVideoError(f"{verdict} listening review of this exact MP4 and captions is required.")


def verify_channel(youtube: Any) -> None:
    result = youtube.channels().list(part="id", mine=True).execute()
    channels = result.get("items", [])
    if result.get("nextPageToken") or [channel["id"] for channel in channels] != [
        DEMO_CHANNEL_ID
    ]:
        raise DemoVideoError(
            "Authorize the existing Kestrel Demo channel before uploading."
        )


def _verified_video(youtube: Any, video_id: str) -> str:
    studio = f"https://studio.youtube.com/video/{video_id}/edit"
    result = youtube.videos().list(part="snippet,status", id=video_id).execute()
    videos = result.get("items", [])
    if len(videos) != 1:
        raise DemoVideoError(
            f"YouTube has not returned the uploaded video yet. Check {studio}."
        )
    video = videos[0]
    status = video["status"]
    if (
        video.get("id") != video_id
        or video["snippet"].get("channelId") != DEMO_CHANNEL_ID
        or status.get("privacyStatus") != "private"
        or status.get("publishAt")
    ):
        raise DemoVideoError(
            f"YouTube did not confirm a private, unscheduled demo. Check {studio}."
        )
    if status.get("uploadStatus") in {"deleted", "failed", "rejected"}:
        raise DemoVideoError(f"YouTube could not process the upload. Check {studio}.")
    return studio


def upload_private(
    directory: Path,
    youtube: Any,
    title: str,
    description: str,
    *,
    made_for_kids: bool,
) -> str:
    from googleapiclient.errors import ResumableUploadError
    from googleapiclient.http import MediaIoBaseUpload

    cut, cut_hash = load_cut(directory)
    receipt = _object((directory / "eye-review.json").read_bytes())
    if receipt.get("exit_code") != 0 or receipt.get("cut_sha256") != cut_hash:
        raise DemoVideoError("Run Eye on this exact Flight cut before uploading.")
    if not isinstance(receipt.get("report"), dict):
        raise DemoVideoError("The Eye receipt is missing its report.")
    _check_eye_report(receipt["report"], _frame_names(cut))
    _check_audio_review(directory, cut, cut_hash)
    if not title.strip() or len(title) > 100 or len(description.encode("utf-8")) > 5000:
        raise DemoVideoError(
            "Use a title of 1–100 characters and a description up to 5,000 bytes."
        )
    if any(char in title or char in description for char in "<>"):
        raise DemoVideoError(
            "YouTube titles and descriptions cannot contain angle brackets."
        )
    state = directory / "youtube-upload.json"
    submitted = directory / "youtube-video-id"
    if submitted.exists() and not state.exists():
        raise DemoVideoError(
            "The cut has a YouTube video ID without its upload receipt. Check Studio before retrying."
        )
    verify_channel(youtube)
    if state.exists():
        if not submitted.exists():
            raise DemoVideoError(
                "A previous upload may have reached YouTube. Check channel content before retrying."
            )
        prior = _object(state.read_bytes())
        if prior.get("cut_sha256") != cut_hash:
            raise DemoVideoError("The cut has changed since its upload attempt.")
        video_id = submitted.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            raise DemoVideoError("Invalid YouTube video ID in the upload receipt.")
        return _verified_video(youtube, video_id)

    with TemporaryDirectory(prefix="kestrel-youtube-cut-") as temporary:
        video = Path(temporary) / "video.mp4"
        shutil.copyfile(directory / "video.mp4", video)
        if _digest(video) != cut["video"]["sha256"]:
            raise DemoVideoError("Video changed while preparing the upload.")

        # Claim the attempt before any upload request. An unknown result must never send a second video.
        with state.open("x", encoding="utf-8") as attempt:
            json.dump({"cut_sha256": cut_hash, "title": title}, attempt)
        with video.open("rb") as source:
            media = MediaIoBaseUpload(
                source, mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True
            )
            request = youtube.videos().insert(
                part="snippet,status",
                body={
                    "snippet": {
                        "title": title,
                        "description": description,
                        "categoryId": "28",
                    },
                    "status": {
                        "privacyStatus": "private",
                        "selfDeclaredMadeForKids": made_for_kids,
                    },
                },
                media_body=media,
                notifySubscribers=False,
            )
            response = None
            try:
                while response is None:
                    _, response = request.next_chunk(num_retries=3)
            except ResumableUploadError:
                if request.resumable_uri is None:
                    # YouTube rejected the session before this request could send media.
                    state.unlink()
                raise
    video_id = response.get("id", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise DemoVideoError(
            "YouTube returned no valid video ID. Check channel content before retrying."
        )
    try:
        with submitted.open("x", encoding="utf-8") as receipt:
            receipt.write(video_id + "\n")
    except OSError as error:
        raise DemoVideoError(
            f"The video upload completed but its ID could not be saved. Check https://studio.youtube.com/video/{video_id}/edit."
        ) from error
    return _verified_video(youtube, video_id)


def _youtube(credentials: Any) -> Any:
    from googleapiclient.discovery import build

    return build("youtube", "v3", credentials=credentials, cache_discovery=False)


def authorize(client_secrets: Path, credentials_file: Path) -> None:
    from google_auth_oauthlib.flow import InstalledAppFlow

    if credentials_file.exists():
        raise DemoVideoError(
            "The credential file already exists. Use it or choose a new path."
        )
    flow = InstalledAppFlow.from_client_secrets_file(
        str(client_secrets),
        scopes=SCOPES,
        autogenerate_code_verifier=True,
    )
    credentials = flow.run_local_server(host="127.0.0.1", port=0, prompt="consent")
    verify_channel(_youtube(credentials))
    if not credentials.refresh_token:
        raise DemoVideoError("Google did not grant offline credentials.")
    fd = os.open(credentials_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        output.write(credentials.to_json())


def main() -> None:
    from google.auth.exceptions import GoogleAuthError
    from google.oauth2.credentials import Credentials
    from googleapiclient.errors import HttpError
    from oauthlib.oauth2 import OAuth2Error

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    review = commands.add_parser("review")
    review.add_argument("cut", type=Path)
    review.add_argument("--config", type=Path, required=True)
    audio = commands.add_parser("review-audio")
    audio.add_argument("cut", type=Path)
    audio.add_argument("--reviewer", required=True)
    audio.add_argument("--result", choices=("pass", "fail"), required=True)
    audio.add_argument("--notes", required=True)
    auth = commands.add_parser("authorize")
    auth.add_argument("--client-secrets", type=Path, required=True)
    auth.add_argument("--credentials", type=Path, required=True)
    upload = commands.add_parser("upload-private")
    upload.add_argument("cut", type=Path)
    upload.add_argument("--credentials", type=Path, required=True)
    upload.add_argument("--title", required=True)
    upload.add_argument("--description", default="")
    audience = upload.add_mutually_exclusive_group(required=True)
    audience.add_argument("--made-for-kids", dest="made_for_kids", action="store_true")
    audience.add_argument(
        "--general-audience", dest="made_for_kids", action="store_false"
    )
    args = parser.parse_args()
    try:
        if args.command == "review":
            print(review_cut(args.cut.resolve(), args.config.resolve()))
        elif args.command == "review-audio":
            print(record_audio_review(args.cut.resolve(), args.reviewer, args.result, args.notes))
        elif args.command == "authorize":
            authorize(args.client_secrets, args.credentials)
        else:
            credentials = Credentials.from_authorized_user_file(
                str(args.credentials), scopes=SCOPES
            )
            print(
                upload_private(
                    args.cut.resolve(),
                    _youtube(credentials),
                    args.title,
                    args.description,
                    made_for_kids=args.made_for_kids,
                )
            )
    except HttpError as error:
        parser.exit(
            1,
            f"YouTube request failed (HTTP {error.resp.status}). If an upload started, rerun to verify its receipt.\n",
        )
    except (GoogleAuthError, OAuth2Error):
        parser.exit(
            1, "Google authorization failed. Check the Kestrel Demo credentials.\n"
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
