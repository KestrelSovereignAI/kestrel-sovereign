"""The public policy files offer no payment for security work.

The bug bounty was withdrawn in #1436, but a copy of it stayed in the
public-repository mirror, and a "Paid Security Audits" offer stayed in both
copies of SECURITY.md. Outside researchers read either as a standing offer.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MIRROR = ROOT / "scripts" / "public_repo_files"

#: Mirrored files that must match their root copy byte for byte.
#: CONTRIBUTING.md is rendered with a header by scripts/sync_public_repo_files.py.
VERBATIM_MIRRORS = ("SECURITY.md", "CODE_OF_CONDUCT.md", "LICENSE")

PUBLIC_POLICY_FILES = sorted(
    {ROOT / name for name in ("SECURITY.md", "CONTRIBUTING.md", "README.md")}
    | set(MIRROR.iterdir())
)

PAYMENT_OFFER = re.compile(
    r"bount|pay[- ]?out|\bpaid\b|\breward|compensat|honorari",
    re.IGNORECASE,
)


@pytest.mark.parametrize("path", PUBLIC_POLICY_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_public_policy_file_offers_payment(path):
    hits = [
        f"{path.relative_to(ROOT)}:{number}: {line.strip()}"
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if PAYMENT_OFFER.search(line)
    ]
    assert hits == []


@pytest.mark.parametrize("name", VERBATIM_MIRRORS)
def test_the_public_mirror_matches_its_root_copy(name):
    assert (MIRROR / name).read_bytes() == (ROOT / name).read_bytes()
