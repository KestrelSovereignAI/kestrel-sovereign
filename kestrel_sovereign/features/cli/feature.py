"""CLI feature: registered feature-owned command-line adapters."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from kestrel_sdk.tools.base import ToolCategory
from kestrel_sdk.tools.result import ToolResult

from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.paged_text import (
    PageRequestError,
    page_request,
    paged_text_result,
)

from .adapters import MAX_LOG_COUNT, CliAdapterError, GitCliAdapter
from .terminal import CliRisk, TerminalExecutionService, redact_secrets

_APPROVAL_TIMEOUT = 300
_SENSITIVE_OPTION_PARTS = (
    "api-key",
    "apikey",
    "auth",
    "credential",
    "key",
    "password",
    "passwd",
    "private-key",
    "pwd",
    "refresh-token",
    "secret",
    "token",
)


class CliFeature(Feature):
    """Expose feature-owned CLI adapters without opening arbitrary shell access."""

    tool_name = "cli"

    def __init__(self, agent=None):
        super().__init__(agent)
        self.terminal = TerminalExecutionService(
            approval_callback=self._approve_cli_command,
        )
        self.adapters = {
            "git": GitCliAdapter(self.terminal),
        }

    @property
    def tool_description(self) -> str:
        return (
            "Run registered, feature-owned CLI workflows using installed tools "
            "and the user's existing CLI authentication. This is not arbitrary shell access."
        )

    async def initialize(self) -> None:
        return None

    def _get_security_feature(self) -> Any:
        if hasattr(self.agent, "get_feature"):
            security = self.agent.get_feature("security")
            if security is not None:
                return security
            security = self.agent.get_feature("SecurityFeature")
            if security is not None:
                return security
        features = getattr(self.agent, "features", None)
        if isinstance(features, dict):
            return features.get("security") or features.get("SecurityFeature")
        return None

    async def _approve_cli_command(self, request: Any) -> bool:
        security = self._get_security_feature()
        queue = getattr(security, "approval_queue", None) if security else None
        if queue is None:
            return False

        try:
            approved, _scope = await queue.request_approval(
                feature_name="cli",
                tool_name=request.command_id or request.argv[0],
                tool_args={
                    "command_id": request.command_id,
                    "risk": (
                        request.risk.value
                        if isinstance(request.risk, CliRisk)
                        else str(request.risk)
                    ),
                    "argv": _approval_argv_summary(request.argv),
                    "argc": len(request.argv),
                    "cwd": str(request.cwd) if request.cwd else None,
                    "env_keys": sorted((request.env or {}).keys()),
                    "timeout": request.timeout,
                },
                timeout=_APPROVAL_TIMEOUT,
            )
        except (TimeoutError, asyncio.TimeoutError):
            return False
        except Exception:
            return False
        return bool(approved)

    @tool(
        name="cli_status",
        description="Show platform metadata and registered CLI adapter tool availability.",
        category=ToolCategory.SYSTEM,
        command_prefix="!cli-status",
    )
    async def cli_status(self) -> ToolResult:
        reports = {}
        for adapter_id, adapter in self.adapters.items():
            report = await adapter.check_availability()
            reports[adapter_id] = {
                "available": report.available,
                "tools": report.tools,
                "commands": [
                    {
                        "id": command.command_id,
                        "description": command.description,
                        "risk": command.risk.value,
                        "tools": list(command.tools),
                    }
                    for command in adapter.commands
                ],
            }
        return ToolResult.ok(
            "CLI adapter status collected.",
            data={
                "platform": self.terminal.platform_metadata(),
                "adapters": reports,
            },
        )

    @tool(
        name="git_status",
        description="Read local repository status via `git status --short --branch`. Refused (working_tree_filter_configured) if the repo's git config, in any scope, defines a filter driver program (`filter.<name>.clean`, `smudge` or `process`), which git would run, or cannot be read. Setting up git-lfs (`git lfs install`; its Debian package does so) puts `filter.lfs` in the user's or system git config, so on such a host this is refused in every repo. A submodule's own uncommitted changes are not shown. repo_path: within allowed repo roots (default cwd).",
        category=ToolCategory.DATA_ACCESS,
        command_prefix="!git-status",
    )
    async def git_status(self, repo_path: str = ".") -> ToolResult:
        try:
            payload = await self.adapters["git"].status(repo_path=repo_path)
        except (CliAdapterError, ValueError) as exc:
            return ToolResult.failed(error=str(exc))
        return ToolResult.ok(
            f"Read git status for {payload['repo_path']}.",
            data=payload,
        )

    @tool(
        name="git_diff",
        description="Read local repository diff via `git diff`, paged. With base_ref and head_ref, the diff of those two commits; otherwise ref (default: the index) against the working tree, without a submodule's own uncommitted changes. The working-tree forms are refused (working_tree_filter_configured) if the repo's git config, in any scope, defines a filter driver program (`filter.<name>.clean`, `smudge` or `process`), which git would run, or cannot be read. Setting up git-lfs (`git lfs install`; its Debian package does so) puts `filter.lfs` in the user's or system git config, so on such a host they are refused in every repo; base_ref with head_ref still works. ref, base_ref, head_ref: single git refs, no ranges/`..`; not ref with the pair. stat_only: list the changed files (`--stat --summary`). path: repo-relative pathspec (no leading `/` or `..`); repo_path: within allowed repo roots (default cwd). Paged like git_show_file: offset and limit in characters; read on from next_offset (null at the end).",
        category=ToolCategory.DATA_ACCESS,
        command_prefix="!git-diff",
    )
    async def git_diff(
        self,
        ref: str = "",
        path: str = "",
        repo_path: str = ".",
        base_ref: str = "",
        head_ref: str = "",
        stat_only: bool = False,
        offset: int = 0,
        limit: Optional[int] = None,
    ) -> ToolResult:
        try:
            page = page_request(offset, limit)
        except PageRequestError as exc:
            return ToolResult.failed(error=str(exc))
        try:
            payload = await self.adapters["git"].diff(
                repo_path=repo_path,
                ref=ref,
                path=path,
                base_ref=base_ref,
                head_ref=head_ref,
                stat_only=stat_only,
            )
        except (CliAdapterError, ValueError) as exc:
            return ToolResult.failed(error=str(exc))
        diff = payload.pop("diff")
        return paged_text_result(
            diff,
            page,
            tool_name="git_diff",
            subject=_diff_subject(payload),
            data=payload,
        )

    @tool(
        name="git_log",
        description="Read local repository commits via `git log --oneline`, newest first: the latest max_count, or with base_ref and head_ref the commits in base_ref..head_ref (single git refs, no `..`; the tool builds the range). max_count is capped at 100 and bounds a range too; truncated means the range holds more, and the oldest are left out: read them with head_ref=next_head_ref, <oldest listed sha>^ (first parent only). repo_path: within allowed repo roots (default cwd).",
        category=ToolCategory.DATA_ACCESS,
        command_prefix="!git-log",
    )
    async def git_log(
        self,
        max_count: int = 20,
        repo_path: str = ".",
        base_ref: str = "",
        head_ref: str = "",
    ) -> ToolResult:
        try:
            payload = await self.adapters["git"].log(
                repo_path=repo_path,
                max_count=max_count,
                base_ref=base_ref,
                head_ref=head_ref,
            )
        except (CliAdapterError, ValueError) as exc:
            return ToolResult.failed(error=str(exc))
        if "base_ref" not in payload:
            return ToolResult.ok(
                f"Read git log for {payload['repo_path']}.",
                data=payload,
            )
        return ToolResult.ok(_log_range_confirmation(payload), data=payload)

    @tool(
        name="git_show_file",
        description="Read a local repository file from a git ref via `git show`, in ranged chunks. ref: single git ref, no ranges/`..`; path: repo-relative pathspec (no leading `/` or `..`); repo_path: within allowed repo roots (default cwd). Each call returns as much as fits the tool-result cap, starting at offset (characters, default 0); limit caps the chunk. Each chunk reports offset, returned_chars, total_chars and next_offset (null at the end). To read on, call once for each batch_offsets entry with limit=batch_limit, all in one response, or call again with offset=next_offset.",
        category=ToolCategory.DATA_ACCESS,
        command_prefix="!git-show-file",
    )
    async def git_show_file(
        self,
        ref: str,
        path: str,
        repo_path: str = ".",
        offset: int = 0,
        limit: Optional[int] = None,
    ) -> ToolResult:
        try:
            page = page_request(offset, limit)
        except PageRequestError as exc:
            return ToolResult.failed(error=str(exc))
        try:
            payload = await self.adapters["git"].show_file(
                repo_path=repo_path,
                ref=ref,
                path=path,
            )
        except (CliAdapterError, ValueError) as exc:
            return ToolResult.failed(error=str(exc))
        content = payload.pop("content")
        return paged_text_result(
            content,
            page,
            tool_name="git_show_file",
            subject=f"{payload['path']} at {payload['ref']}",
            data=payload,
        )

    @tool(
        name="git_merge_base",
        description="Read the merge-base for two local git refs. left_ref/right_ref: single git refs, no ranges/`..`; repo_path: within allowed repo roots (default cwd).",
        category=ToolCategory.DATA_ACCESS,
        command_prefix="!git-merge-base",
    )
    async def git_merge_base(
        self,
        left_ref: str,
        right_ref: str,
        repo_path: str = ".",
    ) -> ToolResult:
        try:
            payload = await self.adapters["git"].merge_base(
                repo_path=repo_path,
                left_ref=left_ref,
                right_ref=right_ref,
            )
        except (CliAdapterError, ValueError) as exc:
            return ToolResult.failed(error=str(exc))
        return ToolResult.ok(
            f"Read git merge-base for {payload['repo_path']}.",
            data=payload,
        )

    @tool(
        name="git_remote_heads",
        description="Read the branch heads on the repository's configured origin via `git ls-remote --heads`, one sha and ref per line. pattern: a plain ref glob (ref-name characters and `*`, e.g. `issue-42-*`). remote: `origin` only, never another remote or a URL; origin must be an https, http, ssh or git URL. repo_path: within allowed repo roots (default cwd). Paged like git_show_file: offset and limit in characters; read on from next_offset (null at the end).",
        category=ToolCategory.DATA_ACCESS,
        command_prefix="!git-remote-heads",
    )
    async def git_remote_heads(
        self,
        pattern: str,
        repo_path: str = ".",
        remote: str = "origin",
        offset: int = 0,
        limit: Optional[int] = None,
    ) -> ToolResult:
        try:
            page = page_request(offset, limit)
        except PageRequestError as exc:
            return ToolResult.failed(error=str(exc))
        try:
            payload = await self.adapters["git"].remote_heads(
                repo_path=repo_path,
                pattern=pattern,
                remote=remote,
            )
        except (CliAdapterError, ValueError) as exc:
            return ToolResult.failed(error=str(exc))
        heads = payload.pop("heads")
        return paged_text_result(
            heads,
            page,
            tool_name="git_remote_heads",
            subject=f"origin heads matching {payload['pattern']}",
            data=payload,
        )


def _log_range_confirmation(payload: dict[str, Any]) -> str:
    """The ``git_log`` range confirmation. When the range was cut it says
    which commits are missing, the oldest, and how to read them."""
    confirmation = (
        f"Read git log {payload['base_ref']}..{payload['head_ref']} "
        f"for {payload['repo_path']}."
    )
    if not payload["truncated"]:
        return confirmation
    count = payload["max_count"]
    confirmation += (
        f" The range holds more than {count} commits: only the newest {count} "
        f"are listed, and the oldest commits in the range are left out."
    )
    if count < MAX_LOG_COUNT:
        confirmation += (
            f" Raise max_count (at most {MAX_LOG_COUNT}) to list more, or read "
            f"the next older page:"
        )
    else:
        confirmation += " To read the next older page,"
    confirmation += (
        f" call again with the same base_ref and "
        f"head_ref={payload['next_head_ref']} (next_head_ref), the parent of "
        f"the oldest commit listed. ^ follows the first parent, so a range "
        f"with merges is not paged exactly that way; for an overview of the "
        f"whole range, call git_diff with the same base_ref and head_ref and "
        f"stat_only."
    )
    return confirmation


def _diff_subject(payload: dict[str, Any]) -> str:
    """What a ``git_diff`` read compares, for its paged-read messages."""
    if payload["base_ref"]:
        compared = f"{payload['base_ref']} to {payload['head_ref']}"
    elif payload["ref"]:
        compared = f"{payload['ref']} to the working tree"
    else:
        compared = "the index to the working tree"
    kind = "diff stat" if payload["stat_only"] else "diff"
    scope = f" for {payload['path']}" if payload["path"] else ""
    return f"git {kind} of {compared}{scope}"


def _approval_argv_summary(argv: list[Any]) -> list[str]:
    """Return an approval-safe argv preview without positional values."""

    summary: list[str] = []
    redact_next = False
    for index, raw_arg in enumerate(argv):
        arg = redact_secrets(str(raw_arg))
        if index == 0:
            summary.append(arg)
            continue
        if redact_next:
            summary.append("[REDACTED]")
            redact_next = False
            continue
        if arg.startswith("--"):
            name, separator, _value = arg.partition("=")
            if _is_sensitive_option(name):
                if separator:
                    summary.append(f"{name}=[REDACTED]")
                else:
                    summary.append(name)
                    redact_next = True
            elif separator:
                summary.append(f"{name}=[ARG]")
            else:
                summary.append(name)
            continue
        if arg.startswith("-") and len(arg) > 1:
            summary.append(_short_option_summary(arg))
            if _is_sensitive_option(arg):
                redact_next = True
            continue
        summary.append("[ARG]")
    return summary


def _is_sensitive_option(option: str) -> bool:
    normalized = option.lstrip("-").lower().replace("_", "-")
    return any(part in normalized for part in _SENSITIVE_OPTION_PARTS)


def _short_option_summary(option: str) -> str:
    if len(option) <= 2:
        return option
    if "=" in option:
        return f"{option[:2]}=[ARG]"
    return f"{option[:2]}[ARG]"
