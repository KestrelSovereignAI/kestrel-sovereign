"""File provenance follows the bytes read through a descriptor."""

from kestrel_sovereign.source_identity import read_file_identity, verified_source_target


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
