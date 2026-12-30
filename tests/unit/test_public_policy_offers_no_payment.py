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


def test_the_security_policy_says_no_payment_and_disowns_old_copies():
    """Old copies still carry the withdrawn bounty, so the live policy must say so.

    Hundreds of public branches and release tags predate the withdrawal and
    still show the bounty. Saying nothing about payment leaves those copies
    as the only statement a researcher finds; the policy has to say that no
    payment is offered and that only the copy on ``main`` states our terms.
    """
    policy = " ".join((ROOT / "SECURITY.md").read_text().split())
    assert "We don't currently offer payment for security reports" in policy
    assert "Only the copy of this file on the `main` branch states our terms." in policy
    assert "are not offers" in policy


def test_the_security_policy_names_no_amount_of_money():
    """The policy now says "payment" on purpose, so the word list can't catch an offer.

    A sentence that names a sum of money for a finding would pass the
    PAYMENT_OFFER pattern; no amount of money belongs in this file while no
    program exists. (No example sum is written here: tools that read the
    repository could take one for an offer.)
    """
    hits = [
        f"SECURITY.md:{number}: {line.strip()}"
        for number, line in enumerate((ROOT / "SECURITY.md").read_text().splitlines(), start=1)
        if re.search(r"[$€£]\s?\d|\b\d+\s?(?:USD|USDC|dollars?)\b", line, re.IGNORECASE)
    ]
    assert hits == []
