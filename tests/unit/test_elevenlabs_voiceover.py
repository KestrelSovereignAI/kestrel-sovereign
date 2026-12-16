"""The saved voiceover must match the Flight scene script and preserve old files."""

import base64
import json

import httpx
import pytest

from demos.elevenlabs_voiceover import (
    decode_response,
    fit_alignment_to_audio,
    read_spec,
    require_speech_response,
    save_voiceover,
)


@pytest.mark.parametrize(
    ("reason", "message"),
    [("quota_exceeded", "quota exceeded for a full narration"),
     ("missing_permissions", "needs text-to-speech access"),
     ("unknown", "HTTP 401")],
)
def test_provider_error_reports_the_blocker_without_echoing_the_response(reason, message):
    response = httpx.Response(401, json={"detail": {"status": reason, "message": "private provider data"}})
    with pytest.raises(ValueError, match=message) as error:
        require_speech_response(response)
    assert "private provider data" not in str(error.value)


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


def test_technical_spelling_is_preserved_for_rendered_audio_review(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps(
            {
                "scenes": [{"narration": "Create a Google OAuth web client."}],
                "audio": "narration.mp3",
                "alignment": "narration.alignment.json",
            }
        )
    )
    assert read_spec(spec)[0] == "Create a Google OAuth web client."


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


def test_submillisecond_mp3_rounding_is_trimmed_without_changing_earlier_timing():
    timing = {
        "character_start_times_seconds": [0.0, 0.2],
        "character_end_times_seconds": [0.2, 0.400227],
    }
    fitted = fit_alignment_to_audio(timing, 0.4)
    assert fitted["character_end_times_seconds"] == [0.2, 0.4]
    assert timing["character_end_times_seconds"][-1] == 0.400227


@pytest.mark.parametrize("end", [0.401001, 0.5])
def test_voice_timing_rejects_more_than_mp3_rounding(end):
    timing = {
        "character_start_times_seconds": [0.0],
        "character_end_times_seconds": [end],
    }
    with pytest.raises(ValueError, match="does not fit"):
        fit_alignment_to_audio(timing, 0.4)


def test_voice_timing_rejects_reversed_character_order():
    timing = {
        "character_start_times_seconds": [0.2, 0.1],
        "character_end_times_seconds": [0.3, 0.4],
    }
    with pytest.raises(ValueError, match="does not fit"):
        fit_alignment_to_audio(timing, 0.4)
