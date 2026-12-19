from copy import deepcopy

import pytest

from kestrel_sovereign.llm.image_utils import IMAGE_CONTEXT_RESERVE, project_image_budget


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user", "content": "Picture", "images": ["encoded-image-data"]},
        {"role": "user", "parts": [
            {"text": "Picture"},
            {"inline_data": {"mime_type": "image/png", "data": "encoded-image-data"}},
        ]},
    ],
    ids=["ollama-images", "gemini-inline-parts"],
)
def test_budget_projects_native_images_without_mutating_the_outbound_message(message):
    original = deepcopy(message)
    projected, reserve = project_image_budget([message])

    assert "Picture" in str(projected)
    assert "encoded-image-data" not in str(projected)
    assert reserve == IMAGE_CONTEXT_RESERVE
    assert message == original
