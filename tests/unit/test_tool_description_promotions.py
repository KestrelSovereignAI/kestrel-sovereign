"""Doc-visibility assertions for #1946.

Several tools documented their allowed enum/format only in the Python
docstring (invisible to the LLM at tool-selection time). These tests pin
the promoted values into the agent-visible ``@tool(description=...)`` so a
future edit can't silently drop them back into a docstring.
"""

from kestrel_sovereign.features.response_audit.feature import ResponseAuditFeature
from kestrel_sovereign.features.security.feature import SecurityFeature
from kestrel_sovereign.features.constitution import ConstitutionFeature
from kestrel_sovereign.features.cli.feature import CliFeature
from kestrel_sovereign.features.bootstrap.feature import BootstrapFeature
from kestrel_sovereign.features.web_search.feature import WebSearchFeature


def _desc(method) -> str:
    return method._tool_schema["description"]


def test_audit_enable_lists_modes():
    desc = _desc(ResponseAuditFeature.enable_audit)
    assert "warn" in desc and "strict" in desc


def test_approve_lists_scopes():
    desc = _desc(SecurityFeature.approve_request)
    assert "once" in desc and "session" in desc and "always" in desc


def test_constitution_documents_two_slot_grammar():
    desc = _desc(ConstitutionFeature.get_constitution)
    for kw in ("book", "chapter", "amendment", "section", "search", "summary"):
        assert kw in desc


def test_git_tools_document_ref_path_conventions():
    diff = _desc(CliFeature.git_diff)
    assert ".." in diff and "pathspec" in diff and "allowed repo roots" in diff

    show = _desc(CliFeature.git_show_file)
    assert ".." in show and "pathspec" in show

    status = _desc(CliFeature.git_status)
    assert "allowed repo roots" in status

    merge_base = _desc(CliFeature.git_merge_base)
    assert "left_ref" in merge_base and "right_ref" in merge_base

    log = _desc(CliFeature.git_log)
    assert "100" in log

    # #4236: a range is two single refs; the tool builds the `..` itself.
    assert "base_ref" in diff and "head_ref" in diff and "stat_only" in diff
    assert "next_offset" in diff
    assert "base_ref" in log and "head_ref" in log and "truncated" in log

    remote_heads = _desc(CliFeature.git_remote_heads)
    assert "origin" in remote_heads and "ref glob" in remote_heads
    assert "never another remote or a URL" in remote_heads


def test_bootstrap_descriptions_carry_conventions():
    add = _desc(BootstrapFeature.bootstrap_add)
    assert "data dir" in add and "BASENAME" in add

    remove = _desc(BootstrapFeature.bootstrap_remove)
    assert "basename" in remove

    list_desc = _desc(BootstrapFeature.bootstrap_list)
    for status in ("loaded", "partial", "not found", "skipped (budget)"):
        assert status in list_desc

    rename = _desc(BootstrapFeature.rename_agent)
    assert "1-64" in rename


def test_web_search_description_documents_max_results_and_disabled():
    desc = _desc(WebSearchFeature.search)
    assert "max_results" in desc
    assert "TAVILY_API_KEY" in desc
