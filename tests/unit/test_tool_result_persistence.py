"""Tests for large tool result persistence — preview with head+tail."""

import pytest

from kestrel_sovereign.agent.orchestrator_engine import (
    _build_persisted_preview,
    PREVIEW_HEAD_CHARS,
    PREVIEW_TAIL_CHARS,
)


class TestBuildPersistedPreview:
    @pytest.mark.parametrize("size", [1, PREVIEW_HEAD_CHARS, PREVIEW_HEAD_CHARS + 200])
    def test_short_result_loses_no_chars(self, size):
        result = "x" * (size - 1) + "Y"
        assert _build_persisted_preview(result, "Read", size) == result

    def test_large_result_has_head_and_tail(self):
        """Result larger than head+tail gets both sections."""
        result = "".join(f"{n:04d}\n" for n in range(2000))
        preview = _build_persisted_preview(result, "Bash", len(result))
        assert "[Large tool output" in preview
        assert "Bash" in preview
        assert f"first {PREVIEW_HEAD_CHARS} chars" in preview
        assert f"last {PREVIEW_TAIL_CHARS} chars" in preview
        assert result[:PREVIEW_HEAD_CHARS] in preview
        assert preview.endswith(result[-PREVIEW_TAIL_CHARS:])

    def test_omitted_count_correct(self):
        """The omitted chars count is accurate."""
        total = 10000
        result = "x" * total
        preview = _build_persisted_preview(result, "Grep", total)
        omitted = total - PREVIEW_HEAD_CHARS - PREVIEW_TAIL_CHARS
        assert f"{omitted:,} chars omitted" in preview

    def test_preserves_tool_name(self):
        result = "x" * 5000
        preview = _build_persisted_preview(result, "web_search", len(result))
        assert "web_search" in preview

    def test_formats_large_numbers_with_commas(self):
        result = "x" * 50000
        preview = _build_persisted_preview(result, "Bash", 50000)
        assert "50,000" in preview

    def test_exact_boundary_head_plus_tail(self):
        """Result exactly at head+tail boundary — no tail needed."""
        exact = PREVIEW_HEAD_CHARS + PREVIEW_TAIL_CHARS
        result = "x" * exact
        preview = _build_persisted_preview(result, "Read", exact)
        assert preview == result

    def test_one_char_over_boundary(self):
        """Result one char over head+tail — tail appears."""
        over = PREVIEW_HEAD_CHARS + PREVIEW_TAIL_CHARS + 1
        result = "A" * PREVIEW_HEAD_CHARS + "B" + "C" * PREVIEW_TAIL_CHARS
        preview = _build_persisted_preview(result, "Read", over)
        assert "Tail" in preview
        assert "1 chars omitted" in preview
        assert "No continuation" in preview

    @pytest.mark.parametrize("cap,total", [(900, 2200), (1000, 9100), (10, 3000)])
    def test_small_cap_counts_what_it_really_drops(self, cap, total):
        preview = _build_persisted_preview("x" * total, "Read", total, cap=cap)
        assert 0 < len(preview) <= cap and preview.startswith("[")
        if cap >= 900:
            shown = preview.count("x")
            assert shown > 0
            assert f"{total - shown:,} chars omitted" in preview
            assert "No continuation" in preview
