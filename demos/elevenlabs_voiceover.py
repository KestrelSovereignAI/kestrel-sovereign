# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.28,<1"]
# ///
"""Generate MP3 narration and character timing for a Flight render spec."""

import argparse
import base64
import binascii
import json
import math
import os
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx


def read_spec(spec: Path) -> tuple[str, Path, Path]:
    raw = json.loads(spec.read_text(encoding="utf-8"))
    scenes = raw.get("scenes") if isinstance(raw, dict) else None
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("The Flight spec must include narrated scenes.")
    lines = []
    for scene in scenes:
        narration = scene.get("narration") if isinstance(scene, dict) else None
        if not isinstance(narration, str) or not narration.strip():
            raise ValueError("Every scene needs narration.")
        lines.append(" ".join(narration.split()))
    paths = []
    for field, suffix in (("audio", ".mp3"), ("alignment", ".json")):
        value = raw.get(field)
        if not isinstance(value, str) or Path(value).suffix != suffix:
            raise ValueError(f"Set {field} to a {suffix} path in the Flight spec.")
        path = (spec.parent / value).resolve()
        if path.exists():
            raise ValueError(
                f"Choose a new {field} output path. {path} already exists."
            )
        if not path.parent.is_dir():
            raise ValueError(
                f"Create the directory for {field} before generating narration."
            )
        paths.append(path)
    return " ".join(lines), paths[0], paths[1]


def decode_response(result: dict, text: str) -> tuple[bytes, dict]:
    try:
        alignment = result["alignment"]
        if alignment["characters"] != list(text):
            raise ValueError(
                "The provider alignment does not match the Flight narration."
            )
        for key in ("character_start_times_seconds", "character_end_times_seconds"):
            if len(alignment[key]) != len(text):
                raise ValueError("The provider did not time every narration character.")
        audio = base64.b64decode(result["audio_base64"], validate=True)
    except (KeyError, TypeError, binascii.Error) as error:
        raise ValueError("ElevenLabs did not return timed audio.") from error
    if not audio:
        raise ValueError("ElevenLabs returned empty audio.")
    return audio, alignment


def audio_duration(audio: bytes) -> float:
    """Measure the encoded MP3, which can end just before provider timing."""
    with TemporaryDirectory(prefix="kestrel-voiceover-") as temporary:
        path = Path(temporary) / "narration.mp3"
        path.write_bytes(audio)
        try:
            result = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "json", str(path)],
                capture_output=True,
                check=True,
            )
            duration = float(json.loads(result.stdout)["format"]["duration"])
        except (OSError, subprocess.CalledProcessError, KeyError, TypeError, ValueError) as error:
            raise ValueError("Could not measure narration MP3 duration with ffprobe.") from error
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("The narration MP3 has no valid duration.")
    return duration


def fit_alignment_to_audio(alignment: dict, duration: float) -> dict:
    """Accept provider millisecond rounding while rejecting a mismatched MP3."""
    starts = alignment["character_start_times_seconds"]
    ends = alignment["character_end_times_seconds"]
    previous_start = previous_end = 0.0
    for start, end in zip(starts, ends, strict=True):
        if (
            type(start) not in (int, float) or type(end) not in (int, float)
            or not math.isfinite(start) or not math.isfinite(end)
            or start < previous_start or end < previous_end or end < start
            or start > duration or end > duration + 0.001
        ):
            raise ValueError("Voice timing does not fit the narration MP3.")
        previous_start, previous_end = start, end
    return {
        **alignment,
        "character_end_times_seconds": [min(end, duration) for end in ends],
    }


def save_voiceover(
    audio_path: Path, timing_path: Path, audio: bytes, timing: dict
) -> None:
    timing_data = (
        json.dumps({"alignment": timing}, ensure_ascii=False) + "\n"
    ).encode()
    # Claim both paths exclusively so a stale spec cannot overwrite an earlier cut.
    audio_created = timing_created = False
    try:
        with audio_path.open("xb") as destination:
            audio_created = True
            with timing_path.open("xb") as alignment:
                timing_created = True
                destination.write(audio)
                alignment.write(timing_data)
    except OSError:
        if timing_created:
            timing_path.unlink(missing_ok=True)
        if audio_created:
            audio_path.unlink(missing_ok=True)
        raise


def require_speech_response(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        payload = response.json()
    except ValueError:
        payload = None
    detail = payload.get("detail") if isinstance(payload, dict) else None
    reason = detail.get("status") if isinstance(detail, dict) else None
    if reason == "quota_exceeded":
        raise ValueError(
            "ElevenLabs quota exceeded for a full narration take. Check the workspace credits and API key limit."
        )
    if reason == "missing_permissions":
        raise ValueError("The configured ElevenLabs API key needs text-to-speech access.")
    raise ValueError(f"ElevenLabs returned HTTP {response.status_code}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--voice-id", required=True)
    parser.add_argument("--model", default="eleven_multilingual_v2")
    args = parser.parse_args()
    try:
        key = os.environ.get("ELEVENLABS_API_KEY")
        if not key:
            raise ValueError("Set ELEVENLABS_API_KEY before generating narration.")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", args.voice_id):
            raise ValueError(
                "Use an ElevenLabs voice ID rather than a voice name or URL."
            )
        text, audio_path, alignment_path = read_spec(args.spec)
        response = httpx.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{args.voice_id}/with-timestamps",
            headers={"xi-api-key": key},
            params={"output_format": "mp3_44100_128"},
            json={"text": text, "model_id": args.model},
            timeout=httpx.Timeout(150, connect=10),
            trust_env=False,
            follow_redirects=False,
        )
        require_speech_response(response)
        audio, timing = decode_response(response.json(), text)
        timing = fit_alignment_to_audio(timing, audio_duration(audio))
        save_voiceover(audio_path, alignment_path, audio, timing)
        print(audio_path)
        print(alignment_path)
    except httpx.HTTPError:
        parser.exit(1, "Could not complete the ElevenLabs request.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
