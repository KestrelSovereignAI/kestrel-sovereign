"""Feature-owned CLI adapters."""

from __future__ import annotations

import ipaddress
import os
import re
import tempfile
from collections.abc import Sequence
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
# ``_run_git`` builds an argv. A command-line ``-c`` outranks every config file,
# so these neutralize config with which a hostile checkout could make a
# "read-only" tool run a program of its choosing (F120, #4269):
#
# - ``core.fsmonitor``, a hook git runs when it refreshes the index (status,
#   diff); empty is off.
# - ``core.hooksPath``: no read runs a hook, and none could be found there.
# - ``core.sshCommand`` (see ``_NETWORK_GIT_SSH_COMMAND``).
# - ``diff.external``; ``diff`` also passes ``--no-ext-diff``, and the
#   environment sets ``GIT_EXTERNAL_DIFF`` empty.
# - ``diff.submodule``: ``diff`` runs ``git diff`` inside each changed
#   submodule, under that submodule's own config and without ``--no-ext-diff``,
#   so its ``diff.<driver>.command`` runs; ``short`` names the commits.
# - ``gpg.program`` and ``gpg.<format>.program``: verifying a signature runs
#   the program of the signature's own format (OpenPGP, X.509 or SSH),
#   whatever ``gpg.format`` says. Git refuses to run an empty program.
# - ``log.showSignature``, which makes ``log`` and ``show`` verify each signed
#   commit; every ``log`` form also passes ``--no-show-signature``.
# - ``protocol.ext.allow``: an ``ext::`` URL runs the command it names, so no
#   URL rewrite in the user's config may turn origin into one.
#
# ``--no-pager`` sets ``GIT_PAGER=cat`` for git and the git it starts, so no
# ``core.pager`` or ``pager.<command>`` runs. ``--no-optional-locks`` keeps a
# read from writing the index. A read of the working tree adds the overrides of
# ``_filter_driver_overrides``, which depend on the repository's config.
_GIT_HARDENING_ARGS = (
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
# that are not commits. ``--no-color`` overrides its ``color.ui=always``, which
# wraps each hash in escape codes even into a pipe.
_GIT_LOG_ARGS = ("log", "--no-show-signature", "--no-color", "--oneline", "--decorate")
# The options of a read of the working tree (``status``, and ``diff`` without a
# ref pair), after the subcommand. Git otherwise runs ``git status`` inside each
# submodule to see whether its work tree is dirty, under the submodule's own
# config, whose filter drivers ``_filter_driver_overrides`` does not read; the
# command-line option also outranks a ``submodule.<name>.ignore`` in config. A
# submodule checked out at a commit other than the recorded one still shows.
_WORKTREE_READ_ARGS = ("--ignore-submodules=dirty",)
# What ``_filter_driver_overrides`` empties for each filter driver: an empty
# command or process is skipped. ``required`` is turned off, or git would fail
# on a required driver that converted nothing.
_FILTER_DRIVER_COMMAND_KEYS = ("clean", "smudge", "process")
# What a byte that is not UTF-8 decodes to in a command's captured output.
_UNDECODABLE = "\ufffd"


class CliAdapterError(RuntimeError):
    """Raised when a registered CLI adapter command fails."""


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

    async def _filter_driver_overrides(self, repo: Path, *, command_id: str) -> list[str]:
        """``-c`` overrides that empty every filter driver ``repo``'s config
        defines, for a read of the working tree.

        Git passes a modified tracked file through the clean filter its
        ``filter`` attribute names before comparing it, and has no switch to
        stop that. A checkout's ``.git/info/attributes`` can name a driver for
        any file, and its config can point ``filter.<driver>.clean`` or
        ``process`` at any program. The drivers are read from the config the
        read itself loads, every scope and include, and each is emptied (see
        ``_FILTER_DRIVER_COMMAND_KEYS``): git then compares the file
        unconverted. Every key is listed and the drivers picked out here: a
        ``--get-regexp`` misses a name that is not UTF-8 under a UTF-8 locale.
        A name that is not UTF-8 (decoded output replaces its bytes) or holds
        ``=`` (``-c`` splits at the first ``=``) cannot be given to ``-c``, so
        a repository defining one is refused. The config is read again by the
        read that follows, so a driver added in between is not emptied.
        """
        result = await self._run_git(
            directory=repo,
            argv=["config", "--list", "--null", "--name-only"],
            command_id=command_id,
            env=_git_env(),
        )
        _require_complete(result)
        drivers: dict[str, None] = {}
        for key in result.stdout.split("\0"):
            section, _, rest = key.partition(".")
            # ``filter.<driver>.<variable>``: the driver is everything between
            # the first and the last dot. ``filter.<variable>`` names none.
            driver, dot, _variable = rest.rpartition(".")
            if section == "filter" and dot:
                drivers[driver] = None
        if any("=" in driver or _UNDECODABLE in driver for driver in drivers):
            raise CliAdapterError(
                "the repository's git config defines a filter driver whose name "
                "is not UTF-8 or contains '=', which a read cannot turn off; the "
                "working tree is not read"
            )
        overrides: list[str] = []
        for driver in drivers:
            for command_key in _FILTER_DRIVER_COMMAND_KEYS:
                overrides += ["-c", f"filter.{driver}.{command_key}="]
            overrides += ["-c", f"filter.{driver}.required=false"]
        return overrides

    async def _run_text(
        self,
        *,
        repo_path: str,
        argv: list[str],
        command_id: str,
        reads_worktree: bool = False,
    ) -> str:
        """``argv`` run in ``repo_path``; a read of the working tree
        (``reads_worktree``) also gets ``_WORKTREE_READ_ARGS`` after its
        subcommand and the repository's ``_filter_driver_overrides``."""
        directory = _validate_local_repo_path(repo_path)
        config_overrides: list[str] = []
        if reads_worktree:
            config_overrides = await self._filter_driver_overrides(
                directory, command_id=command_id
            )
            subcommand, *options = argv
            argv = [subcommand, *_WORKTREE_READ_ARGS, *options]
        result = await self._run_git(
            directory=directory,
            argv=argv,
            command_id=command_id,
            env=_git_env(),
            config_overrides=config_overrides,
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
        config_overrides: Sequence[str] = (),
    ) -> TerminalCommandResult:
        return await self.terminal.run(
            TerminalCommandRequest(
                argv=[
                    "git",
                    *_GIT_HARDENING_ARGS,
                    *config_overrides,
                    "-C",
                    str(directory),
                    *argv,
                ],
                env=env,
                timeout=60,
                risk=CliRisk.READ_ONLY,
                command_id=command_id,
            )
        )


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
