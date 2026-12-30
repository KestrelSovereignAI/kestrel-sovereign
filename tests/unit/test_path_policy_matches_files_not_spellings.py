"""Computer-use path entries decide by file, not by spelling.

The agent chooses how to spell a path. Case- and normalization-insensitive
volumes (the macOS and Windows defaults) and firmlinks give one file many
spellings, so a deny entry must cover all of them, while an allow entry must
never grow to cover a name that may be a different file.
"""

from __future__ import annotations

import os
import stat
import sys
import unicodedata
from pathlib import Path

import pytest

from kestrel_sovereign.features.computer_use.policy import Decision, PathPolicy
from kestrel_sovereign.security import path_identity
from kestrel_sovereign.verified_senders import record as record_module

DATA_FIRMLINK = Path("/System/Volumes/Data")


def _real(path: Path) -> Path:
    return Path(os.path.realpath(path))


def _names_same_file(first: Path, second: Path) -> bool:
    try:
        return first.samefile(second)
    except OSError:
        return False


def _decisions(policy: PathPolicy, path: Path) -> set[Decision]:
    return {policy.evaluate(path, write=write).decision for write in (False, True)}


@pytest.fixture
def tree(tmp_path):
    root = _real(tmp_path)
    secret = root / "proj" / "secret"
    secret.mkdir(parents=True)
    (secret / "k").write_text("secret")
    (root / ".ssh").mkdir()
    (root / ".ssh" / "id").write_text("secret")
    return root


@pytest.mark.parametrize("deny", ["prefix", "glob"])
def test_a_denied_file_is_refused_under_every_spelling_that_names_it(tree, deny):
    entry = str(tree / ".ssh") if deny == "prefix" else "*/.ssh/*"
    policy = PathPolicy(allow=[str(tree)], deny=[entry])
    original = tree / ".ssh" / "id"
    spellings = [tree / name / "id" for name in (".ssh", ".SSH", ".sSh")]
    spellings.append(Path(str(DATA_FIRMLINK) + str(original)))
    checked = 0
    for spelling in spellings:
        if not _names_same_file(spelling, original):
            continue  # this volume does not treat the spelling as the same file
        checked += 1
        assert _decisions(policy, spelling) == {Decision.DENY}, spelling
    assert checked >= 1


def test_a_glob_deny_holds_under_a_firmlink_spelling_of_an_allowed_root(tree):
    aliased = Path(str(DATA_FIRMLINK) + str(tree / "proj" / "secret" / "k"))
    if not _names_same_file(aliased, tree / "proj" / "secret" / "k"):
        pytest.skip("this host has no /System/Volumes/Data firmlink for the tree")
    policy = PathPolicy(allow=[str(tree)], deny=["*/secret/*"])
    assert (
        policy.evaluate(tree / "proj" / "secret" / "k", write=False).decision
        is Decision.DENY
    )
    assert _decisions(policy, aliased) == {Decision.DENY}


def test_a_glob_written_through_a_firmlink_matches_the_files_it_names(tree):
    firmlinked = str(DATA_FIRMLINK) + str(tree)
    if not _names_same_file(Path(firmlinked), tree):
        pytest.skip("this host has no /System/Volumes/Data firmlink for the tree")
    deny_policy = PathPolicy(allow=[str(tree)], deny=[firmlinked + "/*/secret/*"])
    assert _decisions(deny_policy, tree / "proj" / "secret" / "k") == {Decision.DENY}
    allow_policy = PathPolicy(allow=[firmlinked + "/proj/*"], deny=[])
    assert (
        allow_policy.evaluate(tree / "proj" / "notes.md", write=False).decision
        is Decision.ALLOW
    )


def test_a_glob_through_a_symlink_treats_the_targets_name_as_literal(tree):
    target = tree / "data[old]"
    (target / "sec").mkdir(parents=True)
    (target / "sec" / "f").write_text("secret")
    (tree / "datao").mkdir()
    (tree / "link").symlink_to(target)
    allow = PathPolicy(allow=[str(tree / "link") + "/*"], deny=[])
    assert (
        allow.evaluate(tree / "datao" / "x", write=False).decision
        is Decision.REQUIRE_APPROVAL
    )
    assert allow.evaluate(target / "x", write=False).decision is Decision.ALLOW
    deny = PathPolicy(allow=[str(tree)], deny=[str(tree / "link") + "/sec/*"])
    assert _decisions(deny, target / "sec" / "f") == {Decision.DENY}


def test_a_path_that_names_a_file_by_inode_is_refused(tree):
    if sys.platform != "darwin" or not os.path.isdir("/.vol"):
        pytest.skip("macOS volfs only")
    secret = tree / "proj" / "secret" / "k"
    info = os.stat(secret)
    by_inode = Path(f"/.vol/{info.st_dev}/{info.st_ino}")
    if not _names_same_file(by_inode, secret):
        pytest.skip("volfs does not resolve this file here")
    policy = PathPolicy(allow=["/"], deny=[str(tree / "proj" / "secret")])
    assert _decisions(policy, by_inode) == {Decision.DENY}


def test_a_planted_dangling_link_does_not_weaken_a_case_alias_deny(tree):
    (tree / "proj" / "secret" / "Dangling").symlink_to(tree / "nowhere")
    policy = PathPolicy(allow=[str(tree)], deny=["*/secret"])
    assert _decisions(policy, tree / "proj" / "SECRET") == {Decision.DENY}


def test_a_new_file_under_a_case_alias_of_a_denied_name_is_refused(tree):
    policy = PathPolicy(allow=[str(tree)], deny=["*/.env", str(tree / "secrets")])
    assert policy.evaluate(tree / ".ENV", write=True).decision is Decision.DENY
    assert policy.evaluate(tree / "SECRETS" / "k", write=True).decision is Decision.DENY


@pytest.mark.parametrize("entry", ["*/caf?", "*/café", "prefix"])
def test_a_normalization_alias_of_a_denied_name_is_refused(tree, entry):
    nfc = unicodedata.normalize("NFC", "café")
    nfd = unicodedata.normalize("NFD", "café")
    (tree / nfc).mkdir()
    deny = str(tree / nfc) if entry == "prefix" else unicodedata.normalize("NFC", entry)
    policy = PathPolicy(allow=[str(tree)], deny=[deny])
    for spelling in (nfc, nfd):
        assert (
            policy.evaluate(tree / spelling, write=False).decision is Decision.DENY
        ), spelling


def test_an_allow_entry_never_covers_an_unproven_alias(tree):
    policy = PathPolicy(allow=[str(tree / "newproj")], deny=[])
    # Neither spelling exists yet, so nothing proves they name one directory.
    assert (
        policy.evaluate(tree / "NEWPROJ" / "x", write=False).decision
        is Decision.REQUIRE_APPROVAL
    )
    # An allowed path stays allowed under its own spelling.
    assert (
        policy.evaluate(tree / "newproj" / "x", write=False).decision is Decision.ALLOW
    )


def test_an_allow_entry_covers_a_proven_alias_of_its_directory(tree):
    alias = tree / "PROJ" / "notes.md"
    policy = PathPolicy(allow=[str(tree / "proj")], deny=[])
    expected = (
        Decision.ALLOW
        if _names_same_file(tree / "PROJ", tree / "proj")
        else Decision.REQUIRE_APPROVAL
    )
    assert policy.evaluate(alias, write=False).decision is expected


def test_a_parent_of_a_prefix_entry_is_not_within_it(tree):
    policy = PathPolicy(allow=[str(tree / "proj")], deny=[str(tree / ".ssh" / "inner")])
    assert policy.evaluate(tree, write=False).decision is Decision.REQUIRE_APPROVAL
    assert (
        policy.evaluate(tree / ".ssh", write=False).decision
        is Decision.REQUIRE_APPROVAL
    )


def test_a_relative_entry_that_does_not_exist_stays_inert(tree, monkeypatch):
    monkeypatch.chdir(tree)
    policy = PathPolicy(allow=["relproj"], deny=[])
    assert (
        policy.evaluate(tree / "relproj" / "x", write=False).decision
        is Decision.REQUIRE_APPROVAL
    )


def test_an_unreadable_directory_yields_a_decision_not_an_error(tree):
    locked = tree / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        policy = PathPolicy(allow=[str(tree)], deny=[str(tree / "LOCKED")])
        assert policy.evaluate(locked / "x", write=False).decision is Decision.DENY
        assert (
            policy.evaluate(tree / ("n" * 300) / "x", write=False).decision
            is Decision.ALLOW
        )
    finally:
        locked.chmod(stat.S_IRWXU)


def test_resolving_the_stored_spelling_never_opens_a_file(tree, monkeypatch):
    real_open = os.open
    opened: list[str] = []

    def spy(path, flags, mode=0o777, *, dir_fd=None):
        opened.append(os.fspath(path))
        assert stat.S_ISDIR(os.lstat(path, dir_fd=dir_fd).st_mode), (
            f"opened a non-directory: {path}"
        )
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(path_identity.os, "open", spy)
    fifo = tree / "pipe"
    os.mkfifo(fifo)
    for leaf in (tree / ".ssh" / "id", fifo, tree / "proj" / "secret" / "k"):
        path_identity.stored_spelling(leaf)
    policy = PathPolicy(allow=[str(tree)], deny=["*/secret/*", str(tree / ".ssh")])
    policy.evaluate(tree / ".ssh" / "id", write=False)
    policy.evaluate(fifo, write=False)


@pytest.mark.skipif(
    not hasattr(__import__("fcntl"), "F_GETPATH"), reason="needs F_GETPATH"
)
def test_stored_spelling_reports_the_volumes_spelling(tree):
    alias = tree / "PROJ" / "SECRET" / "k"
    if not _names_same_file(alias, tree / "proj" / "secret" / "k"):
        pytest.skip("case-sensitive volume")
    assert path_identity.stored_spelling(alias) == tree / "proj" / "secret" / "k"


def test_a_dangling_link_never_proves_a_volume_case_sensitive(tmp_path):
    probe_dir = tmp_path / "only-a-link"
    probe_dir.mkdir()
    (probe_dir / "Link").symlink_to(tmp_path / "missing")
    assert path_identity._filesystem_is_case_insensitive(probe_dir) is not False


def test_record_check_refuses_a_record_an_allow_entry_spelled_in_another_case_covers(
    tmp_path,
):
    record = _real(tmp_path) / "shared" / "sender-identities.json"
    with pytest.raises(record_module.SenderIdentityRecordPathError, match="allow-list"):
        record_module.refuse_agent_owned_record_path(
            record,
            agent="kite",
            agent_owned=[],
            computer_use_allow=[str(_real(tmp_path) / "SHARED")],
        )
