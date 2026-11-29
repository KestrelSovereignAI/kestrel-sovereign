"""Feature-owned CLI adapters."""

from __future__ import annotations

import ipaddress
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .terminal import (
    CliCommandDefinition,
    CliRisk,
    CliToolDeclaration,
    TerminalCommandRequest,
    TerminalCommandResult,
    TerminalExecutionService,
    redact_secrets,
)


_GIT_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@~^+-]{0,255}$")
# A ``git ls-remote`` pattern: ref-name characters plus the ``*`` wildcard.
_GIT_REF_GLOB_RE = re.compile(r"^[A-Za-z0-9*][A-Za-z0-9._/*+-]{0,255}$")
MAX_LOG_COUNT = 100
_ORIGIN_REMOTE = "origin"
# Git's own known-safe protocols (``protocol.allow``), plus ssh's aliases.
_NETWORK_URL_SCHEMES = frozenset({"https", "http", "ssh", "git", "git+ssh", "ssh+git"})
# ``[user@]host:path``, git's scp-like ssh form. A host of at least two
# characters keeps a drive letter (``C:path``) out.
_SCP_LIKE_URL_RE = re.compile(r"^(?:[A-Za-z0-9._-]+@)?[A-Za-z0-9][A-Za-z0-9.-]+:\S+$")
# The scp-like form with a bracketed host, ``user@[address]:path`` (the
# ``user@`` optional). Git takes the host out of the brackets and runs ssh on
# it; only a plain IPv6 address is read in this form.
_SCP_LIKE_BRACKETED_URL_RE = re.compile(
    r"^(?:[A-Za-z0-9._-]+@)?\[(?P<address>[^\]]*)\]:\S+$"
)
_PLAIN_IPV6_RE = re.compile(r"[0-9A-Fa-f:.]+")
# ``<transport>::<address>``, git's remote-helper form, decided as git's
# ``transport_get`` does: ``::`` straight after the URL's leading run of scheme
# characters (the first alphanumeric) runs ``git-remote-<run>``, an empty run
# included (``::x`` runs ``git-remote-``). A ``::`` anywhere else, such as in a
# bracketed IPv6 host, is not a helper.
_REMOTE_HELPER_URL_RE = re.compile(r"^(?:[A-Za-z0-9][A-Za-z0-9+.-]*)?::")
# ``--stat`` sizes its lines to an 80-column terminal and shortens a long path
# to ``.../tail``, which a caller cannot pass back as ``path``. An explicit
# name width of a filesystem's longest path (PATH_MAX is 4096), which a
# repository's ``diff.statNameWidth`` cannot narrow, and a fixed graph width
# print whole every path a checkout can hold; a rename prints as git's
# ``{old => new}``.
_DIFF_STAT_ARGS = ("--stat=4200,4096", "--stat-graph-width=40", "--summary")
# ``<rev>^@`` (every parent) and ``<rev>^-`` (``<rev>^..<rev>``) each name
# several revisions; no ref name may contain ``^``.
_MULTI_REVISION_SUFFIX_RE = re.compile(r"\^[@-]")
_GIT_ENV_KEYS = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "SYSTEMROOT",
    "WINDIR",
)
# ``git_remote_heads``, the one command that leaves the machine, also gets what
# lets the operator's own ``git ls-remote origin`` reach origin: the ssh agent,
# curl's proxy and CA-bundle variables (lower- and upper-case, as curl reads
# them), and the variables that locate the system and global git config. The
# local commands never see these.
_GIT_NETWORK_ENV_KEYS = (
    "SSH_AUTH_SOCK",
    "http_proxy",
    "HTTP_PROXY",
    "https_proxy",
    "HTTPS_PROXY",
    "all_proxy",
    "ALL_PROXY",
    "no_proxy",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "GIT_SSL_CAINFO",
    "GIT_SSL_CAPATH",
    "XDG_CONFIG_HOME",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    "GIT_CONFIG_NOSYSTEM",
)
# The ssh command of the network read. The hardening prefix sets an empty
# ``core.sshCommand``, which git treats as set: it would run an empty program
# rather than ``ssh``. ``GIT_SSH_COMMAND`` outranks ``core.sshCommand``, and
# ``BatchMode`` makes a missing key or an unknown host key fail at once instead
# of prompting on the terminal.
_NETWORK_GIT_SSH_COMMAND = "ssh -o BatchMode=yes"

# Every git command the adapter runs starts ``git <_GIT_HARDENING_ARGS>``; only
# ``_run_git`` builds an argv. A command-line ``-c`` outranks every config file.
# What this prefix and the refusal below establish against a checkout's config
# (F120, #4269, #4274), and all they claim:
#
# - ``core.fsmonitor`` is empty, so git runs no fsmonitor hook when it
#   refreshes the index (status, diff).
# - ``gpg.program`` and each ``gpg.<format>.program`` are empty and
#   ``log.showSignature`` is false, and every ``log`` form also passes
#   ``--no-show-signature`` (``_GIT_LOG_ARGS``), so no read verifies a
#   signature. Verifying one runs the program of the signature's own format
#   (OpenPGP, X.509 or SSH), whatever ``gpg.format`` says; git refuses to run an
#   empty program.
# - A read of the working tree is refused when the repository's effective config
#   defines a filter driver program (``_refuse_configured_filter_drivers``).
# - Git colours no read's output (#4274). ``color.ui``, the default of every
#   ``color.<command>`` key, is never, and so are ``color.status`` and
#   ``color.diff``, which outrank it for ``status`` and for ``diff``, ``log``
#   and ``show``. A key set to ``always`` colours output even into a pipe, and
#   ``status`` takes no ``--no-color``.
#
# This is not a claim that no governed read runs a program a checkout chose.
# Open, known exceptions: #4270 (``core.worktree`` moves a working-tree read
# outside the allowed roots), #4271 (a partial clone's lazy fetch runs
# ``remote.<name>.uploadpack``) and #4272 (``git_show_file`` of a gitlink runs
# ``diff.<driver>.textconv``).
#
# The prefix's other entries are outside these claims. ``core.hooksPath`` points
# at nothing; ``core.sshCommand`` is empty (see ``_NETWORK_GIT_SSH_COMMAND``);
# ``diff.external`` is empty (``diff`` also passes ``--no-ext-diff`` and the
# environment sets ``GIT_EXTERNAL_DIFF`` empty); ``diff.submodule=short`` shows
# a changed submodule as its commits rather than running ``git diff`` inside
# it; ``protocol.ext.allow=never`` turns down an ``ext::`` URL. ``--no-pager``
# sets ``GIT_PAGER=cat`` for git and the git it starts, and
# ``--no-optional-locks`` keeps a read from writing the index.
_GIT_HARDENING_ARGS = (
    "-c", "color.diff=never",
    "-c", "color.status=never",
    "-c", "color.ui=never",
    "-c", "core.fsmonitor=",
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.sshCommand=",
    "-c", "diff.external=",
    "-c", "diff.submodule=short",
    "-c", "gpg.program=",
    "-c", "gpg.openpgp.program=",
    "-c", "gpg.x509.program=",
    "-c", "gpg.ssh.program=",
    "-c", "log.showSignature=false",
    "-c", "protocol.ext.allow=never",
    "--no-pager",
    "--no-optional-locks",
)
# The start of every ``log`` form. ``--no-show-signature`` overrides a
# repository's ``log.showSignature`` (see above), which would also print lines
# that are not commits. ``--no-color`` keeps each hash uncoloured, as the
# prefix's ``color.*=never`` also does.
_GIT_LOG_ARGS = ("log", "--no-show-signature", "--no-color", "--oneline", "--decorate")
# The options of a read of the working tree (``status``, and ``diff`` without a
# ref pair), after the subcommand. Git otherwise runs ``git status`` inside each
# submodule to see whether its work tree is dirty, under the submodule's own
# config, which ``_refuse_configured_filter_drivers`` does not read; the
# command-line option also outranks a ``submodule.<name>.ignore`` in config. A
# submodule checked out at a commit other than the recorded one still shows.
_WORKTREE_READ_ARGS = ("--ignore-submodules=dirty",)
# How ``_refuse_configured_filter_drivers`` reads the effective config: every
# key of every scope, includes and conditional includes, a linked worktree's
# ``config.worktree`` and command-line ``-c``, each after its scope, all
# NUL-separated. Every key is listed and the filter keys picked out here: a
# ``git config --get-regexp`` misses a key whose driver name is not UTF-8 under
# a UTF-8 locale, though git still runs that driver.
_CONFIG_LIST_ARGS = (
    "config", "--list", "--null", "--name-only", "--show-scope", "--includes",
)
# A key naming a filter driver's program, as ``git config --list`` writes it:
# ``filter.<driver>.<clean|smudge|process>``, the driver any name, empty
# included. Its value is never read: an empty value is refused too.
_FILTER_DRIVER_PROGRAM_KEY_RE = re.compile(
    r"filter\..*\.(?:clean|smudge|process)", re.DOTALL | re.IGNORECASE
)
# The prefix's own ``-c core.fsmonitor=``, which git lists in every listing it
# writes: a listing without it is not git's whole listing.
_CONFIG_LISTING_WITNESS = ("command", "core.fsmonitor")
# How much of the checkout-controlled listing a refusal quotes.
_REFUSAL_SHOWN_KEYS = 3
_REFUSAL_SHOWN_CHARS = 120


class CliAdapterError(RuntimeError):
    """Raised when a registered CLI adapter command fails."""


class WorkingTreeFilterConfiguredError(CliAdapterError):
    """A read of the working tree refused before git reads it (#4269).

    Git passes a tracked file through the filter driver its ``filter``
    attribute names to compare it, and has no switch to stop that; a checkout
    can name a driver for any file and point the driver at any program. The
    read is refused when the repository's effective config defines a filter
    driver program, and when that config could not be read or its listing
    parsed: either way it is not known that git would run nothing.
    """

    reason = "working_tree_filter_configured"

    def __init__(self, problem: str) -> None:
        super().__init__(
            f"{self.reason}: {problem}, so git_status and git_diff without "
            "base_ref and head_ref are refused before git reads the working "
            "tree. git_diff with base_ref and head_ref, git_log and "
            "git_show_file read committed history and are not refused."
        )


@dataclass
class CliAvailabilityReport:
    adapter_id: str
    tools: dict[str, dict[str, Any]]

    @property
    def available(self) -> bool:
        return all(
            tool["available"] for tool in self.tools.values() if tool["required"]
        )


class FeatureCliAdapter:
    """Base contract for feature-specific CLI adapters."""

    adapter_id = "base"
    tools: tuple[CliToolDeclaration, ...] = ()
    commands: tuple[CliCommandDefinition, ...] = ()

    def __init__(self, terminal: TerminalExecutionService):
        self.terminal = terminal

    async def check_availability(self) -> CliAvailabilityReport:
        statuses: dict[str, dict[str, Any]] = {}
        for tool in self.tools:
            availability = await self.terminal.which(tool.name)
            statuses[tool.name] = {
                "required": tool.required,
                "available": availability.available,
                "path": availability.path,
                "version": availability.version,
            }
        return CliAvailabilityReport(adapter_id=self.adapter_id, tools=statuses)


class GitCliAdapter(FeatureCliAdapter):
    """Read-only local repository inspection through `git`."""

    adapter_id = "git"
    tools = (
        CliToolDeclaration("git", required=True),
    )
    commands = (
        CliCommandDefinition(
            "git.status",
            "Read local repository status using `git status --short --branch`.",
            CliRisk.READ_ONLY,
            ("git",),
        ),
        CliCommandDefinition(
            "git.diff",
            "Read local repository diff output.",
            CliRisk.READ_ONLY,
            ("git",),
        ),
        CliCommandDefinition(
            "git.log",
            "Read recent local repository commit history.",
            CliRisk.READ_ONLY,
            ("git",),
        ),
        CliCommandDefinition(
            "git.show_file",
            "Read a file from a local repository ref.",
            CliRisk.READ_ONLY,
            ("git",),
        ),
        CliCommandDefinition(
            "git.merge_base",
            "Read the merge-base for two local refs.",
            CliRisk.READ_ONLY,
            ("git",),
        ),
        CliCommandDefinition(
            "git.remote_heads",
            "Read the branch heads of the repository's configured origin "
            "remote using `git ls-remote --heads`.",
            CliRisk.READ_ONLY,
            ("git",),
        ),
    )

    async def status(self, *, repo_path: str = ".") -> dict[str, Any]:
        result = await self._run_text(
            repo_path=repo_path,
            argv=["status", "--short", "--branch"],
            command_id="git.status",
            reads_worktree=True,
        )
        return {
            "repo_path": str(_validate_local_repo_path(repo_path)),
            "status": result,
        }

    async def diff(
        self,
        *,
        repo_path: str = ".",
        ref: str = "",
        path: str = "",
        base_ref: str = "",
        head_ref: str = "",
        stat_only: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(stat_only, bool):
            raise CliAdapterError("stat_only must be a boolean")
        safe_ref = safe_base = safe_head = ""
        if base_ref or head_ref:
            if ref:
                raise CliAdapterError(
                    "give either ref or base_ref and head_ref, not both"
                )
            safe_base, safe_head = _validate_git_ref_pair(base_ref, head_ref)
            revisions = [safe_base, safe_head]
        elif ref:
            safe_ref = _validate_git_ref(ref, name="ref")
            revisions = [safe_ref]
        else:
            revisions = []
        safe_path = _validate_git_pathspec(path) if path else ""

        argv = ["diff", "--no-ext-diff", "--no-textconv"]
        if stat_only:
            argv.extend(_DIFF_STAT_ARGS)
        argv.extend(revisions)
        # Two refs end with ``--`` so git takes both as revisions: without it a
        # head_ref that names a file, and no revision, is read as a pathspec.
        if safe_path or len(revisions) == 2:
            argv.append("--")
        if safe_path:
            argv.append(safe_path)

        result = await self._run_text(
            repo_path=repo_path,
            argv=argv,
            command_id="git.diff",
            # Without a ref pair one side of the diff is the working tree.
            reads_worktree=len(revisions) != 2,
        )
        return {
            "repo_path": str(_validate_local_repo_path(repo_path)),
            "ref": safe_ref,
            "base_ref": safe_base,
            "head_ref": safe_head,
            "path": safe_path,
            "stat_only": stat_only,
            "diff": result,
        }

    async def log(
        self,
        *,
        repo_path: str = ".",
        max_count: int = 20,
        base_ref: str = "",
        head_ref: str = "",
    ) -> dict[str, Any]:
        # The @tool schema now advertises max_count as an integer (SDK 0.29
        # annotation resolution), so the model sends an int; _validate_positive_int
        # remains as the bounds guard (rejects < 1 / non-canonical values).
        count = min(_validate_positive_int(max_count, "max_count"), MAX_LOG_COUNT)
        if base_ref or head_ref:
            return await self._log_range(
                repo_path=repo_path,
                count=count,
                base_ref=base_ref,
                head_ref=head_ref,
            )
        result = await self._run_text(
            repo_path=repo_path,
            argv=[*_GIT_LOG_ARGS, "--max-count", str(count)],
            command_id="git.log",
        )
        return {
            "repo_path": str(_validate_local_repo_path(repo_path)),
            "max_count": count,
            "log": result,
        }

    async def _log_range(
        self,
        *,
        repo_path: str,
        count: int,
        base_ref: str,
        head_ref: str,
    ) -> dict[str, Any]:
        """The commits in ``base_ref..head_ref``, newest first.

        A range is a closed set, so a caller must be able to tell all of it
        from its newest ``count`` commits: git is asked for one more, and
        ``truncated`` says whether it had one. The commits a cut range leaves
        out are its oldest; ``next_head_ref`` is the head of the next older
        page, ``<oldest listed hash>^`` (the first parent), with the same base,
        and ``None`` when the range is listed whole. ``_GIT_LOG_ARGS`` keeps
        every line a commit and its hash uncoloured, so the hash taken for
        ``next_head_ref`` is a ref.
        """
        safe_base, safe_head = _validate_git_ref_pair(base_ref, head_ref)
        revision_range = _git_revision_range(safe_base, safe_head)
        result = await self._run_text(
            repo_path=repo_path,
            argv=[*_GIT_LOG_ARGS, "--max-count", str(count + 1), revision_range, "--"],
            command_id="git.log",
        )
        # ``--oneline`` writes each commit as one line ending in "\n", starting
        # with its abbreviated hash; a subject is the first paragraph joined
        # into one line, and may hold other line separators (`` ``).
        commits = result.split("\n")
        if commits[-1] == "":
            commits.pop()
        listed = commits[:count]
        truncated = len(commits) > count
        return {
            "repo_path": str(_validate_local_repo_path(repo_path)),
            "max_count": count,
            "base_ref": safe_base,
            "head_ref": safe_head,
            "log": "".join(f"{commit}\n" for commit in listed),
            "truncated": truncated,
            "next_head_ref": (
                f"{listed[-1].split(' ', 1)[0]}^" if truncated else None
            ),
        }

    async def show_file(
        self,
        *,
        repo_path: str = ".",
        ref: str = "HEAD",
        path: str,
    ) -> dict[str, Any]:
        safe_ref = _validate_git_ref(ref, name="ref")
        safe_path = _validate_git_pathspec(path)
        result = await self._run_text(
            repo_path=repo_path,
            argv=["show", f"{safe_ref}:{safe_path}"],
            command_id="git.show_file",
        )
        return {
            "repo_path": str(_validate_local_repo_path(repo_path)),
            "ref": safe_ref,
            "path": safe_path,
            "content": result,
        }

    async def merge_base(
        self,
        *,
        repo_path: str = ".",
        left_ref: str,
        right_ref: str,
    ) -> dict[str, Any]:
        safe_left = _validate_git_ref(left_ref, name="left_ref")
        safe_right = _validate_git_ref(right_ref, name="right_ref")
        result = await self._run_text(
            repo_path=repo_path,
            argv=["merge-base", safe_left, safe_right],
            command_id="git.merge_base",
        )
        return {
            "repo_path": str(_validate_local_repo_path(repo_path)),
            "left_ref": safe_left,
            "right_ref": safe_right,
            "merge_base": result.strip(),
        }

    async def remote_heads(
        self,
        *,
        repo_path: str = ".",
        pattern: str,
        remote: str = _ORIGIN_REMOTE,
    ) -> dict[str, Any]:
        """The branch heads of the repository's configured origin that match
        ``pattern``, as ``git ls-remote --heads`` prints them.

        Only ``remote.origin.url`` is read from the repository, and it must be
        a network URL. ``ls-remote`` then runs in an empty scratch directory
        that git cannot climb out of, so it loads no repository's config: a
        hostile checkout's ``credential.helper``, ``remote.origin.uploadpack``,
        ``core.gitProxy``, ``protocol.*.allow`` or ``url.*.insteadOf`` never
        applies to the network read. Credential helpers and URL rewrites from
        the user's own system and global config still do, and ssh runs as
        ``ssh -o BatchMode=yes`` (see ``_isolated_network_git_env``).
        """
        if remote != _ORIGIN_REMOTE:
            raise CliAdapterError(
                "remote must be 'origin': only the repository's configured "
                "origin is read, never another remote or a URL"
            )
        safe_pattern = _validate_git_ref_glob(pattern)
        safe_repo_path = _validate_local_repo_path(repo_path)
        origin_url = await self._origin_url(safe_repo_path)
        with tempfile.TemporaryDirectory(prefix="kestrel-git-ls-remote-") as raw:
            scratch = Path(raw).resolve()
            result = await self._run_git(
                directory=scratch,
                argv=["ls-remote", "--heads", "--", origin_url, safe_pattern],
                command_id="git.remote_heads",
                env=_isolated_network_git_env(scratch),
            )
        _require_complete(result)
        return {
            "repo_path": str(safe_repo_path),
            "remote": _ORIGIN_REMOTE,
            "pattern": safe_pattern,
            "heads": result.redacted_stdout,
        }

    async def _origin_url(self, repo: Path) -> str:
        """The first ``remote.origin.url``, the one git fetches from."""
        result = await self._run_git(
            directory=repo,
            argv=["config", "--local", "--get-all", "remote.origin.url"],
            command_id="git.remote_heads",
            env=_git_env(),
        )
        # ``git config --get-all`` exits 1, silently, when the key is unset.
        if result.returncode == 1 and not result.timed_out and not result.stderr.strip():
            raise CliAdapterError(
                "the repository has no origin remote (remote.origin.url is not set)"
            )
        _require_complete(result)
        # The raw value: redaction would break a URL that embeds a token, and
        # the URL is only passed to git, never returned.
        urls = [line for line in result.stdout.split("\n") if line]
        if not urls:
            raise CliAdapterError(
                "the repository has no origin remote (remote.origin.url is not set)"
            )
        return _validate_origin_url(urls[0])

    async def _refuse_configured_filter_drivers(
        self, repo: Path, *, command_id: str
    ) -> None:
        """Raise ``WorkingTreeFilterConfiguredError`` unless ``repo``'s
        effective config is read whole and defines no filter driver program.

        The config is read the way the read that follows loads it: the same
        prefix, environment and directory (``_CONFIG_LIST_ARGS``). Any key
        ``filter.<driver>.clean``, ``smudge`` or ``process`` refuses the read,
        whatever its value. So do a ``git config`` that fails or times out, a
        listing past the capture limit, and a listing that is not
        NUL-terminated ``scope, key`` pairs. Only key names are read, so the
        size of the checkout's config never sizes an argv. The config is read
        again by the read itself, so a driver another process adds in between
        is not caught.
        """
        result = await self._run_git(
            directory=repo,
            argv=list(_CONFIG_LIST_ARGS),
            command_id=command_id,
            env=_git_env(),
        )
        if result.truncated_stdout or result.truncated_stderr:
            problem = "its listing exceeded the capture limit"
        elif result.timed_out:
            problem = "it timed out"
        elif result.returncode != 0:
            stderr = result.stderr.strip().splitlines()
            problem = f"it exited {result.returncode}" + (
                f" ({_quote_listing_text(stderr[0])})" if stderr else ""
            )
        else:
            try:
                configured = _filter_driver_program_keys(result.stdout)
            except ValueError:
                problem = "its listing could not be parsed"
            else:
                if not configured:
                    return
                shown = ", ".join(
                    f"{_quote_listing_text(key)} ({_quote_listing_text(scope)})"
                    for scope, key in configured[:_REFUSAL_SHOWN_KEYS]
                )
                more = len(configured) - _REFUSAL_SHOWN_KEYS
                raise WorkingTreeFilterConfiguredError(
                    "the repository's git config defines filter driver programs, "
                    f"which git runs on working-tree files: {shown}"
                    + (f" and {more} more" if more > 0 else "")
                )
        raise WorkingTreeFilterConfiguredError(
            "the repository's git config could not be read to check for filter "
            f"driver programs: `git config --list` failed, {problem}"
        )

    async def _run_text(
        self,
        *,
        repo_path: str,
        argv: list[str],
        command_id: str,
        reads_worktree: bool = False,
    ) -> str:
        """``argv`` run in ``repo_path``. A read of the working tree
        (``reads_worktree``) is first refused if the repository configures a
        filter driver (``_refuse_configured_filter_drivers``), and gets
        ``_WORKTREE_READ_ARGS`` after its subcommand."""
        directory = _validate_local_repo_path(repo_path)
        if reads_worktree:
            await self._refuse_configured_filter_drivers(
                directory, command_id=command_id
            )
            subcommand, *options = argv
            argv = [subcommand, *_WORKTREE_READ_ARGS, *options]
        result = await self._run_git(
            directory=directory,
            argv=argv,
            command_id=command_id,
            env=_git_env(),
        )
        _require_complete(result)
        return result.redacted_stdout

    async def _run_git(
        self,
        *,
        directory: Path,
        argv: list[str],
        command_id: str,
        env: dict[str, str],
    ) -> TerminalCommandResult:
        return await self.terminal.run(
            TerminalCommandRequest(
                argv=["git", *_GIT_HARDENING_ARGS, "-C", str(directory), *argv],
                env=env,
                timeout=60,
                risk=CliRisk.READ_ONLY,
                command_id=command_id,
            )
        )


def _filter_driver_program_keys(listing: str) -> list[tuple[str, str]]:
    """The ``(scope, key)`` pairs of ``listing``, a ``_CONFIG_LIST_ARGS``
    listing, whose key names a filter driver program.

    Raises ``ValueError`` when the listing is not ``scope NUL key NUL``
    pairs, or lacks the prefix's own command-line key
    (``_CONFIG_LISTING_WITNESS``), as an empty listing does. A byte that is
    not UTF-8 decodes to U+FFFD but takes no ASCII byte with it, so the
    separators, the ``filter`` section and the variable name, all ASCII, read
    as git wrote them.
    """
    if not listing.endswith("\0"):
        raise ValueError("the config listing does not end with NUL")
    fields = listing[:-1].split("\0")
    if len(fields) % 2 or not all(fields):
        raise ValueError("the config listing is not scope and key pairs")
    pairs = list(zip(fields[0::2], fields[1::2]))
    if _CONFIG_LISTING_WITNESS not in pairs:
        raise ValueError("the config listing lacks the command-line keys")
    return [
        (scope, key)
        for scope, key in pairs
        if _FILTER_DRIVER_PROGRAM_KEY_RE.fullmatch(key)
    ]


def _quote_listing_text(text: str) -> str:
    """``text`` from a checkout-controlled listing, bounded, with control
    characters escaped and secret-looking values redacted, for a refusal."""
    if len(text) > _REFUSAL_SHOWN_CHARS:
        text = text[:_REFUSAL_SHOWN_CHARS] + "..."
    return redact_secrets(repr(text)[1:-1])


def _require_complete(result: TerminalCommandResult) -> None:
    if not result.ok:
        raise CliAdapterError(
            result.redacted_stderr or f"git command exited {result.returncode}"
        )
    if result.truncated_stdout or result.truncated_stderr:
        raise CliAdapterError("git command output exceeded the capture limit")


def _validate_positive_int(value: int | str, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise CliAdapterError(f"{name} must be a positive integer") from exc
    if parsed < 1 or str(value).strip() != str(parsed):
        raise CliAdapterError(f"{name} must be a positive integer")
    return parsed


def _validate_local_repo_path(repo_path: str) -> Path:
    if not isinstance(repo_path, str) or not repo_path.strip() or "\x00" in repo_path:
        raise CliAdapterError("repo_path must be a local directory")
    path = Path(repo_path).expanduser().resolve()
    if not path.is_dir():
        raise CliAdapterError("repo_path must be an existing local directory")
    allowed_roots = _allowed_git_repo_roots()
    if not any(_path_is_relative_to(path, root) for root in allowed_roots):
        roots = ", ".join(str(root) for root in allowed_roots)
        raise CliAdapterError(f"repo_path must be under an allowed root: {roots}")
    return path


def _allowed_git_repo_roots() -> tuple[Path, ...]:
    roots = [Path.cwd().resolve()]
    configured = os.environ.get("KESTREL_CLI_ALLOWED_REPO_ROOTS", "")
    for raw_root in configured.split(os.pathsep):
        if raw_root.strip():
            roots.append(Path(raw_root).expanduser().resolve())
    return tuple(dict.fromkeys(roots))


def _path_is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _git_env() -> dict[str, str]:
    env = {key: value for key in _GIT_ENV_KEYS if (value := os.environ.get(key))}
    env.update(
        {
            "GIT_EXTERNAL_DIFF": "",
            "GIT_OPTIONAL_LOCKS": "0",
        }
    )
    return env


def _isolated_network_git_env(scratch: Path) -> dict[str, str]:
    env = _git_env()
    # Iterate the environment rather than look each name up: on Windows the
    # lookup is case-insensitive, and ``http_proxy`` and ``HTTP_PROXY`` would
    # both name the one variable.
    env.update(
        {
            key: value
            for key, value in os.environ.items()
            if key in _GIT_NETWORK_ENV_KEYS and value
        }
    )
    env.update(
        {
            # Repository discovery stops at the scratch directory, which holds
            # no repository, so git reads only system and global config.
            "GIT_CEILING_DIRECTORIES": str(scratch.parent),
            # Fail on missing credentials rather than wait on a terminal.
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_SSH_COMMAND": _NETWORK_GIT_SSH_COMMAND,
        }
    )
    return env


def _validate_git_ref(ref: str, *, name: str) -> str:
    if not isinstance(ref, str) or not ref.strip() or "\x00" in ref:
        raise CliAdapterError(f"{name} must be a non-empty git ref")
    safe_ref = ref.strip()
    if safe_ref.startswith("-") or not _GIT_REF_RE.fullmatch(safe_ref):
        raise CliAdapterError(f"{name} is not a safe git ref")
    if ".." in safe_ref:
        raise CliAdapterError(f"{name} must not contain revision ranges")
    if _MULTI_REVISION_SUFFIX_RE.search(safe_ref):
        raise CliAdapterError(
            f"{name} must name a single revision: '^@' and '^-' name several"
        )
    return safe_ref


def _validate_git_ref_pair(base_ref: str, head_ref: str) -> tuple[str, str]:
    if not base_ref or not head_ref:
        raise CliAdapterError("base_ref and head_ref must be given together")
    return (
        _validate_git_ref(base_ref, name="base_ref"),
        _validate_git_ref(head_ref, name="head_ref"),
    )


def _git_revision_range(base_ref: str, head_ref: str) -> str:
    """``base_ref..head_ref`` from two refs each validated as a single ref.

    The ``..`` is built here, never taken from a caller. A base ending in
    ``.`` would turn it into ``...``, the symmetric difference, so it is
    refused; ``_validate_git_ref`` already refuses a leading ``.`` in head.
    """
    if base_ref.endswith("."):
        raise CliAdapterError("base_ref must not end with '.'")
    return f"{base_ref}..{head_ref}"


def _validate_git_ref_glob(pattern: str) -> str:
    if not isinstance(pattern, str) or not pattern.strip() or "\x00" in pattern:
        raise CliAdapterError("pattern must be a non-empty ref glob")
    safe_pattern = pattern.strip()
    if (
        not _GIT_REF_GLOB_RE.fullmatch(safe_pattern)
        or ".." in safe_pattern
        or "//" in safe_pattern
        or safe_pattern.endswith("/")
    ):
        raise CliAdapterError(
            "pattern must be a plain ref glob: ref-name characters and '*' only"
        )
    return safe_pattern


def _validate_origin_url(url: str) -> str:
    """``url`` when it is a network URL that git reaches without running a
    program of the repository's choosing; otherwise refused.

    A local path or ``file://`` URL runs ``git-upload-pack`` in a repository
    the checkout chose, and ``<transport>::<address>`` runs a remote helper.
    An IPv6 host is read in brackets: a URL's host, bracketed or not, is
    checked by ``urlsplit``, and the scp-like form has its own check
    (``_validate_bracketed_scp_like_url``). A refusal does not echo the URL,
    which may embed a credential.
    """
    refusal = CliAdapterError(
        "origin is not a network remote: only an https, http, ssh or git "
        "origin is read, never a local path or a remote helper"
    )
    if (
        url.startswith("-")
        or _REMOTE_HELPER_URL_RE.match(url)
        or any(char.isspace() or not char.isprintable() for char in url)
    ):
        raise refusal
    if "://" in url:
        try:
            parts = urlsplit(url)
            parts.port  # a port that is not a number raises ValueError
        except ValueError:
            # Not chained: urlsplit's message quotes the host or port.
            raise refusal from None
        hostname = parts.hostname or ""
        # Git matches its built-in schemes case-sensitively and hands any
        # other (``SSH://``) to a ``git-remote-<scheme>`` helper, so the
        # scheme is compared as written; ``urlsplit`` lowercases it.
        if (
            url.split("://", 1)[0] not in _NETWORK_URL_SCHEMES
            or not hostname
            or hostname.startswith("-")
            or (parts.username or "").startswith("-")
        ):
            raise refusal
        return url
    # A bracketed host where git's ``host_end`` finds one in a non-URL: at the
    # start, or at the first ``@[``.
    if url.startswith("[") or "@[" in url:
        return _validate_bracketed_scp_like_url(url)
    if _SCP_LIKE_URL_RE.fullmatch(url):
        return url
    raise refusal


def _validate_bracketed_scp_like_url(url: str) -> str:
    """``url`` when it is the scp-like ``user@[<IPv6 address>]:path`` (the
    ``user@`` optional); any other bracketed scp-like origin is refused by
    name.

    The scp-like form reads hostname characters only (``_SCP_LIKE_URL_RE``),
    and in brackets exactly one more shape, a plain IPv6 address. Git also
    reads ``[host:port]:path``, ``[user@host:port]:path``, an IPv4 address or
    a zone index (``%en0``) in brackets, and passes what the brackets hold to
    ssh; those are refused, and each has an ``ssh://`` spelling. The refusal
    does not echo the URL.
    """
    match = _SCP_LIKE_BRACKETED_URL_RE.fullmatch(url)
    # Git's ``host_end`` opens the host at the first ``@[``, even one in the
    # path, and only otherwise at a leading ``[``: the brackets read here must
    # be the ones git takes the host from.
    git_bracket = url.find("@[") + 1
    if (
        match is None
        or match.start("address") - 1 != git_bracket
        or not _is_plain_ipv6_address(match.group("address"))
    ):
        raise CliAdapterError(
            "origin uses git's bracketed scp-like form, which is read only as "
            "git@[2001:db8::1]:path: an optional user of letters, digits, "
            "'.', '_' or '-' and '@', a plain IPv6 address with no zone index "
            "in the brackets, then ':' and a path; write any other host as an "
            "ssh:// URL (ssh://git@host:22/path)"
        )
    return url


def _is_plain_ipv6_address(address: str) -> bool:
    """An IPv6 address of hex digits, ``:`` and ``.`` only (no zone index)."""
    if not _PLAIN_IPV6_RE.fullmatch(address):
        return False
    try:
        ipaddress.IPv6Address(address)
    except ValueError:
        return False
    return True


def _validate_git_pathspec(path: str) -> str:
    if not isinstance(path, str) or not path or path.startswith("/") or "\x00" in path:
        raise CliAdapterError("path must be a relative repository path")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise CliAdapterError("path must not contain empty, '.', or '..' segments")
    if path.startswith("-"):
        raise CliAdapterError("path must not look like a command option")
    return path
