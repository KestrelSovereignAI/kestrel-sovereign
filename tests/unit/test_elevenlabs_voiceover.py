"""The saved voiceover must match the Flight scene script and preserve old files."""

import base64
import json

import pytest

from demos.elevenlabs_voiceover import decode_response, read_spec, save_voiceover


def test_flight_spec_resolves_outputs_and_joins_scene_narration(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "scenes": [
                    {"narration": " Open the Console. "},
                    {"narration": "Choose\nGoogle Drive."},
                ],
                "audio": "narration.mp3",
                "alignment": "narration.alignment.json",
            }
        )
    )
    assert read_spec(spec) == (
        "Open the Console. Choose Google Drive.",
        tmp_path / "narration.mp3",
        tmp_path / "narration.alignment.json",
    )
    (tmp_path / "narration.mp3").write_bytes(b"existing")
    with pytest.raises(ValueError, match="already exists"):
        read_spec(spec)


def test_decode_requires_timing_for_the_exact_script():
    result = {
        "audio_base64": base64.b64encode(b"narration").decode(),
        "alignment": {
            "characters": list("Hi"),
            "character_start_times_seconds": [0, 0.2],
            "character_end_times_seconds": [0.2, 0.4],
        },
    }
    assert decode_response(result, "Hi") == (b"narration", result["alignment"])
    with pytest.raises(ValueError, match="does not match"):
        decode_response(result, "Ho")
    result["alignment"]["character_end_times_seconds"].pop()
    with pytest.raises(ValueError, match="did not time every"):
        decode_response(result, "Hi")


def test_conflicting_alignment_preserves_the_existing_file_and_clears_new_audio(
    tmp_path,
):
    audio = tmp_path / "narration.mp3"
    timing = tmp_path / "narration.alignment.json"
    timing.write_bytes(b"earlier alignment")
    with pytest.raises(FileExistsError):
        save_voiceover(audio, timing, b"new audio", {})
    assert not audio.exists()
    assert timing.read_bytes() == b"earlier alignment"
