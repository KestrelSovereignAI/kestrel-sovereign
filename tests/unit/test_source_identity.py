"""File provenance follows the bytes read through a descriptor."""

import errno
import os
import stat
from threading import Thread
from types import SimpleNamespace

import pytest

from kestrel_sovereign import _regular_file as regular_file
from kestrel_sovereign._regular_file import NotARegularFileError, RegularFileLengthChangedError
from kestrel_sovereign.source_identity import (
    read_file_identity, read_regular_file_identity, verified_source_target,
)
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


class _OsWithFstat:
    """The real os module with a replacement fstat."""

    def __init__(self, fstat):
        self.fstat = fstat

    def __getattr__(self, name):
        return getattr(os, name)


def _reporting_size(delta):
    def fstat(fd):
        info = os.fstat(fd)
        fields = list(info[:10])
        fields[stat.ST_SIZE] = info.st_size + delta
        return os.stat_result(fields)
    return _OsWithFstat(fstat)


@pytest.mark.parametrize("delta, relation", [(-1, "longer"), (1, "shorter")])
def test_regular_file_identity_refuses_a_length_change_while_reading(
    tmp_path, monkeypatch, delta, relation,
):
    path = tmp_path / "AGENTS.md"
    path.write_bytes(b"Doctrine bytes\n")
    monkeypatch.setattr(regular_file, "os", _reporting_size(delta))

    with pytest.raises(RegularFileLengthChangedError, match=f"is {relation} than the"):
        read_regular_file_identity(path)
    # The ordinary reader does not measure the length.
    assert read_file_identity(path)[0] == b"Doctrine bytes\n"


def test_regular_file_identity_reads_the_descriptor_it_checked(tmp_path):
    target = tmp_path / "target.md"
    target.write_bytes(b"contents\r\n")
    alias = tmp_path / "TOOLS.md"
    alias.symlink_to(target)

    content, identity = read_regular_file_identity(alias)

    assert (content, identity) == read_file_identity(alias)
    assert verified_source_target(alias, identity) == str(target)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are POSIX-only")
def test_regular_file_identity_refuses_a_fifo_without_waiting_for_a_writer(tmp_path):
    fifo = tmp_path / "AGENTS.md"
    os.mkfifo(fifo)
    outcome = []

    def read():
        try:
            read_regular_file_identity(fifo)
        except OSError as exc:
            outcome.append(exc)

    reader = Thread(target=read, daemon=True)
    reader.start()
    reader.join(5)
    if reader.is_alive():
        # Release the regressed blocking open so the test can report it.
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        reader.join(5)
        pytest.fail("Opening a FIFO waited for a writer")
    assert len(outcome) == 1 and isinstance(outcome[0], NotARegularFileError)


def test_ordinary_reader_keeps_bytes_when_descriptor_metadata_fails(tmp_path, monkeypatch):
    path = tmp_path / "EXTRA.md"
    path.write_bytes(b"Readable doctrine\n")

    def eio(fd):
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(source_identity, "os", SimpleNamespace(
        fstat=eio, stat=os.stat, path=os.path,
    ))
    monkeypatch.setattr(regular_file, "os", _OsWithFstat(eio))

    # Verification keeps readable bytes with an unknown identity; the strict
    # ratification reader refuses what it could not check.
    assert read_file_identity(path) == (b"Readable doctrine\n", None)
    with pytest.raises(OSError) as refused:
        read_regular_file_identity(path)
    assert refused.value.errno == errno.EIO
