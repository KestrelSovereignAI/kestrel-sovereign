"""References to large subagent tool results, read back in pages (#4582).

A feature subagent reads with its tools and answers the orchestrator in its own
words. When a tool returns more than the orchestrator's tool-result cap, the
subagent must not re-type it (its reply is capped, see
``SUBAGENT_MAX_OUTPUT_TOKENS``). It returns a *ref* beside its result instead:

    {"tool": ..., "args": ..., "revision": ..., "total_chars": ..., "sha256": ...}

There is no blob store. The orchestrator reads the text itself, by calling
``tool`` with ``args`` plus ``offset`` and ``limit`` (both: a declared tool
called with neither may return its whole text, as the subagent's call did);
each page fits the cap.
``args`` name the pinned ``revision``, so every page comes from the text the
subagent read, and the pages joined in order hash to ``sha256``.

Only a tool that declares such a read gets refs: :func:`paged_read` marks a
``@tool`` method that

* takes ``offset`` and ``limit`` (characters) and returns each page within the
  tool-result cap, as :func:`~kestrel_sovereign.features.paged_text.paged_text_result`
  does;
* takes the revision to read as ``revision_arg``; and
* reports, in its result's ``data``, the immutable ``revision`` it read and the
  text as ``content``.

A tool without the declaration gets no ref; its large results are bounded by
the subagent's output cap alone.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

logger = logging.getLogger(__name__)

_PAGED_READ_DECLARATION = "_kestrel_paged_read"

#: The paging arguments a declared tool takes, and a ref's ``args`` omit.
PAGE_ARGS = ("offset", "limit")


@dataclass(frozen=True)
class PagedRead:
    """A ``@tool``'s declaration that it reads its text again, in pages, at a
    pinned revision. ``revision_arg`` is the argument that names the revision."""

    revision_arg: str


def paged_read(*, revision_arg: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Declare that a ``@tool`` method supports a paged, revision-pinned read.

    The method must take ``revision_arg``, ``offset`` and ``limit``; one that
    does not is refused when its class is defined, not when a ref fails to
    page.
    """

    def declare(func: Callable[..., Any]) -> Callable[..., Any]:
        parameters = inspect.signature(func).parameters
        missing = [name for name in (revision_arg, *PAGE_ARGS) if name not in parameters]
        if missing:
            raise TypeError(
                f"{getattr(func, '__qualname__', func)!r} declares a paged read but "
                f"takes no {', '.join(missing)} argument"
            )
        setattr(func, _PAGED_READ_DECLARATION, PagedRead(revision_arg=revision_arg))
        return func

    return declare


def declared_paged_read(tool: Any) -> Optional[PagedRead]:
    """The paged read ``tool`` (an ``AgentTool`` wrapping a method) declares, if any."""
    declaration = getattr(getattr(tool, "func", None), _PAGED_READ_DECLARATION, None)
    return declaration if isinstance(declaration, PagedRead) else None


def text_sha256(text: str) -> str:
    """The digest a ref and every page of its text report for ``text``."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def result_ref(
    tool_name: str,
    args: Mapping[str, Any],
    result: Any,
    declaration: PagedRead,
    *,
    cap: int,
) -> Optional[dict[str, Any]]:
    """The ref for one tool result, or ``None`` when it needs none or has none.

    ``result`` is the serialized result the subagent's model was sent, and
    ``args`` the arguments the tool ran with. A result within ``cap`` needs
    no ref. A larger one gets a ref only when it holds its whole text and
    names the revision it read: a page of a text cannot vouch for the whole
    text's length or digest. A declared tool whose result names no revision or
    no text is logged as the contract violation it is.
    """
    if not isinstance(result, Mapping) or len(json.dumps(result)) <= cap:
        return None
    data = result.get("data")
    content = data.get("content") if isinstance(data, Mapping) else None
    revision = data.get("revision") if isinstance(data, Mapping) else None
    if not isinstance(content, str) or not isinstance(revision, str) or not revision:
        if result.get("success") is not False:
            logger.error(
                "Tool %s declares a paged read, but its result names no revision "
                "or no content; no ref was made for it",
                tool_name,
            )
        return None
    whole = data.get("offset") in (None, 0) and data.get("total_chars") in (None, len(content))
    if not whole:
        logger.info("No ref for %s: its result over the cap is a page, not the whole text", tool_name)
        return None
    pinned = {name: value for name, value in args.items() if name not in PAGE_ARGS}
    pinned[declaration.revision_arg] = revision
    return {
        "tool": tool_name,
        "args": pinned,
        "revision": revision,
        "total_chars": len(content),
        "sha256": text_sha256(content),
    }
