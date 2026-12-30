"""The public policy files offer no payment for security work, and exist once.

The bug bounty was withdrawn in #1436, but a second copy of SECURITY.md under
``scripts/public_repo_files/`` kept offering it, and a "Paid Security Audits"
offer stayed in both copies. Outside researchers read either as a standing
offer. The copies are gone; these tests keep them gone and keep the one
remaining copy of each file honest.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).resolve().parents[2]

#: Files that state what the project offers or asks of outside contributors.
#: Each exists exactly once, at the repository root.
POLICY_FILE_NAMES = ("SECURITY.md", "CONTRIBUTING.md", "CODE_OF_CONDUCT.md")

PUBLIC_POLICY_FILES = [ROOT / name for name in (*POLICY_FILE_NAMES, "README.md")]

PAYMENT_OFFER = re.compile(
    r"bount|pay[- ]?out|\bpaid\b|\breward|compensat|honorari",
    re.IGNORECASE,
)


def _tracked_paths() -> list[PurePosixPath]:
    listing = subprocess.check_output(
        ["git", "--no-optional-locks", "ls-files", "-z"], cwd=ROOT
    ).decode()
    return [PurePosixPath(name) for name in listing.split("\0") if name]


def test_each_policy_file_exists_once_at_the_root():
    """A second copy drifts from the first, and the stale one still reads as an offer."""
    tracked = _tracked_paths()
    for name in POLICY_FILE_NAMES:
        assert PurePosixPath(name) in tracked, f"{name} is missing from the repository root"
    names = {name.upper() for name in POLICY_FILE_NAMES}
    copies = sorted(
        str(path)
        for path in tracked
        if path.name.upper() in names and str(path) not in POLICY_FILE_NAMES
    )
    assert copies == []


@pytest.mark.parametrize("path", PUBLIC_POLICY_FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_no_public_policy_file_offers_payment(path):
    hits = [
        f"{path.relative_to(ROOT)}:{number}: {line.strip()}"
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if PAYMENT_OFFER.search(line)
    ]
    assert hits == []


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
