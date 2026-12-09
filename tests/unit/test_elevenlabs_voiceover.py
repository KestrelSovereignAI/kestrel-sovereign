"""The saved voiceover must match the Flight scene script and preserve old files."""

import base64
import json

import pytest

from demos.elevenlabs_voiceover import (
    check_spoken_narration,
    decode_response,
    fit_alignment_to_audio,
    read_spec,
    save_voiceover,
)


def test_ambiguous_spoken_term_fails_before_synthesis():
    for term in ("OAuth", "OAuth2"):
        with pytest.raises(ValueError, match=f"Rewrite {term} for spoken narration"):
            check_spoken_narration(
                f"Create a Google Personal mode {term} web client under the account."
            )
    check_spoken_narration(
        "In Google’s Personal mode setup, choose a web application. "
        "Then open MCP connectors and enable AI agent use for those client IDs."
    )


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


def test_ambiguous_spoken_term_in_spec_is_rejected_before_audio_output(tmp_path):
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
    with pytest.raises(ValueError, match="Rewrite OAuth for spoken narration"):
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
