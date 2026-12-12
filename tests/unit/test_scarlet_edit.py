"""Invalid edits must stop before reaching the local engine."""

import math

import pytest

from demos.scarlet_edit import Scene, Trim
from demos.scarlet_video import ScarletVideoError


@pytest.mark.parametrize("start,end", [
    (True, 2), (1, math.nan), (math.inf, 2), (1, math.inf), (-1, 2), (1, 1), (3, 2)
])
def test_reject_invalid_edges(start, end):
    with pytest.raises(ScarletVideoError):
        Trim(start, end)


@pytest.mark.parametrize("version,parent", [("head", None), ("v2", "head"), ("v2", "v2")])
def test_require_exact_distinct_saved_versions(version, parent):
    with pytest.raises(ScarletVideoError):
        Scene("project", "media", "clip", version, Trim(1, 3), parent)
