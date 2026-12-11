"""File provenance follows the bytes read through a descriptor."""

from kestrel_sovereign.source_identity import read_file_identity, verified_source_target
from kestrel_sovereign import source_identity


def test_retargeted_symlink_cannot_claim_bytes_from_prior_target(tmp_path):
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("first")
    second.write_text("second")
    alias = tmp_path / "TOOLS.md"
    alias.symlink_to(first)

    content, identity = read_file_identity(alias)
    alias.unlink()
    alias.symlink_to(second)

    assert content == b"first"
    assert verified_source_target(alias, identity) is None


def test_unchanged_alias_reports_its_read_target(tmp_path):
    target = tmp_path / "target.md"
    target.write_text("contents")
    alias = tmp_path / "TOOLS.md"
    alias.symlink_to(target)

    content, identity = read_file_identity(alias)

    assert content == b"contents"
    assert verified_source_target(alias, identity) == str(target)


def test_retarget_during_source_verification_is_refused(tmp_path, monkeypatch):
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("first")
    second.write_text("second")
    alias = tmp_path / "TOOLS.md"
    alias.symlink_to(first)
    _, identity = read_file_identity(alias)
    original_stat = source_identity.os.stat

    def stat_then_retarget(path, *args, **kwargs):
        info = original_stat(path, *args, **kwargs)
        alias.unlink()
        alias.symlink_to(second)
        return info

    monkeypatch.setattr(source_identity.os, "stat", stat_then_retarget)

    assert verified_source_target(alias, identity) is None
