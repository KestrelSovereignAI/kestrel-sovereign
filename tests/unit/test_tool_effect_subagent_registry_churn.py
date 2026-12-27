"""A feature subagent's turn survives another request remounting tools (#4712).

On 2026-12-26 two Meridian turns ended HTTP 502 ``tool_effect_outcome_unconfirmed``
one millisecond after a GitHub subagent returned, although every effect was
confirmed. In both, an earlier ``computer_use`` mount had evicted a remote MCP
owner, and the console's MCP OAuth request remounted it while the GitHub
subagent ran, evicting GitHub's direct tools. The release that served them
(9db82c4f8) checked the dispatcher's registry generation again after the
subagent returned, so that unrelated mount raised ``ResourceConflict`` after
the leaf had returned, which became an uncertain effect. Main validates the
selected registration instead (#4467).

These tests run the same turn through the normal invoke path: the real
LLMService on a scripted Ollama route, the real ComputerUse and feature
subagents, the effect journal and its scope, with GitHub and the model faked
over ``httpx.MockTransport``. The remount runs on a task created outside the
turn, as the separate OAuth request was.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from kestrel_sdk.features.base import Feature as SDKFeature, tool as sdk_tool
from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown

from kestrel_sovereign.agent.tool_allowlist import registry_generation
from tests.shared.booted_agent import booted_agent
from tests.unit.test_computer_use_feature import _f137_config
from tests.unit.test_generation_gate import _invoke_client

pytestmark = [pytest.mark.asyncio, pytest.mark.timeout(120)]

MODEL = "churn-4712-model"
REMOTE_OWNER = "mcp:remote-4712"
REPO = "octo/churn"
ISSUE = 987123
COMMENT = "Settled once: churn-4712 comment body"
# The comment tool's registration, as the feature's own tool door claims it.
TOOL = "GitHubFeature/add_github_issue_comment"
NOTES = "churn-4712 file contents\n"
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


class _GitHub:
    """The GitHub REST surface the stand-in feature calls; records every request."""

    def __init__(self):
        self.requests: list[tuple[str, str]] = []
        self.on_post = None
        self.lose_post_response = False
        self.unknown_conflict_on_post = False

    async def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.method, request.url.path))
        if request.method == "GET":
            return httpx.Response(200, json=[{"id": 1, "body": "first comment"}])
        if self.on_post is not None:
            await self.on_post()
        if self.lose_post_response:
            # Sent and accepted, but the answer never arrived: a genuinely
            # uncertain write.
            raise httpx.ReadTimeout("response lost", request=request)
        if self.unknown_conflict_on_post:
            # A conflict whose cause says the write may have happened: it
            # already requires reconciliation, so the journal keeps it unwrapped.
            raise ResourceConflict("PRIVATE conflict") from ResourceOutcomeUnknown(
                "PRIVATE outcome unknown")
        return httpx.Response(201, json={"id": 99, "body": json.loads(request.content)["body"]})

    def count(self, method: str) -> int:
        return sum(1 for seen, _ in self.requests if seen == method)


def _github_feature(github: _GitHub):
    """An SDK feature with the real GitHub feature's tool and owner names."""

    class GitHubFeature(SDKFeature):
        tool_description = "GitHub issues and comments"

        @property
        def tool_name(self):
            return "github"

        async def initialize(self):
            self._client = httpx.AsyncClient(
                transport=httpx.MockTransport(github.handle), base_url="https://api.github.test",
            )

        async def shutdown(self):
            await self._client.aclose()

        @sdk_tool(name="get_github_issue_comments", description="List the comments on an issue")
        async def get_github_issue_comments(self, repo: str, issue_number: int) -> dict:
            response = await self._client.get(f"/repos/{repo}/issues/{issue_number}/comments")
            response.raise_for_status()
            return {"success": True, "comments": response.json()}

        @sdk_tool(name="add_github_issue_comment", description="Add a comment to an issue")
        async def add_github_issue_comment(self, repo: str, issue_number: int, body: str) -> dict:
            response = await self._client.post(
                f"/repos/{repo}/issues/{issue_number}/comments", json={"body": body},
            )
            response.raise_for_status()
            return {"success": True, "id": response.json()["id"]}

    return GitHubFeature


def _remote_tools(count: int):
    """Stand-ins for a remote MCP server's tools, mounted as one owner."""
    from kestrel_sdk.tools.base import ToolCategory, ToolSchema

    async def execute(**_kwargs):
        return {"success": True}

    return [
        SimpleNamespace(
            name=f"remote_tool_{index}",
            schema=ToolSchema(name=f"remote_tool_{index}", description="remote",
                              parameters={}, category=ToolCategory.UTILITY),
            native_actions={},
            execute=execute,
        )
        for index in range(count)
    ]


class _RemoteRemount:
    """Another request's MCP reconnect: it remounts a remote owner once.

    The task is created before the turn, so the turn admits none of its work.
    """

    def __init__(self, agent):
        self.agent = agent
        self.requested = asyncio.Event()
        self.done = asyncio.Event()
        self.generations: tuple[int, int] | None = None
        self.github_evicted = False
        self.task = asyncio.create_task(self._run())

    async def _run(self):
        await self.requested.wait()
        before = registry_generation(self.agent)
        self.agent.register_dynamic_tools(REMOTE_OWNER, _remote_tools(18))
        self.generations = (before, registry_generation(self.agent))
        self.github_evicted = (
            "github" not in self.agent._explored_features
            and "get_github_issue_comments" not in self.agent._direct_tools
        )
        self.done.set()

    async def __call__(self):
        self.requested.set()
        await self.done.wait()


class _Model:
    """A scripted Ollama daemon: the orchestrator and both subagents.

    Subagent requests are told apart by their ``Task:`` prompt, which
    ``execute_as_subagent`` writes, so the script does not depend on which
    tools the registry currently advertises.
    """

    NOTES_TASK = "read the notes file"

    def __init__(self, notes_path: str, github_call: tuple[str, dict], after_github_tool=None):
        self.notes_path = notes_path
        self.github_call = github_call
        self.after_github_tool = after_github_tool
        self.orchestrator_calls = 0

    @staticmethod
    def _reply(content="", tool_calls=()):
        message = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = [
                {"function": {"name": name, "arguments": arguments}}
                for name, arguments in tool_calls
            ]
        reply = {"model": MODEL, "message": message, "done": True, "done_reason": "stop",
                 "prompt_eval_count": 11, "eval_count": 7}
        return httpx.Response(200, headers={"content-type": "application/x-ndjson"},
                              content=(json.dumps(reply) + "\n").encode())

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/chat":
            # Embeddings: no model, so retrieval degrades exactly as offline.
            return httpx.Response(404, json={"error": "model not found"})
        messages = json.loads(request.content)["messages"]
        task = next((m["content"] for m in messages if m["role"] == "user"
                     and str(m["content"]).startswith("Task: ")), None)
        answered = messages[-1]["role"] == "tool"
        if task is None:
            self.orchestrator_calls += 1
            if self.orchestrator_calls == 1:
                return self._reply(tool_calls=[
                    ("computer_use", {"task": self.NOTES_TASK}),
                    ("github", {"task": "work on the issue comments"}),
                ])
            return self._reply("Both steps are done.")
        if task.startswith(f"Task: {self.NOTES_TASK}"):
            if not answered:
                return self._reply(tool_calls=[("fs_read", {"path": self.notes_path})])
            return self._reply("Read the notes.")
        if not answered:
            return self._reply(tool_calls=[self.github_call])
        if self.after_github_tool is not None:
            await self.after_github_tool()
        return self._reply("Finished with GitHub.")


def _ollama_route(agent, model: _Model) -> dict:
    import ollama

    from kestrel_sovereign.llm.provider_registry import ProviderRegistry

    info = ProviderRegistry({})._build_route(
        "ollama", "local", {"is_cloud": False},
        {"adapter": "OllamaAdapter", "host": "http://ollama.test:11434",
         "model": MODEL, "max_output_tokens": 1024},
    )
    [provider] = agent.llm_service._convert_providers_format([info])
    provider["client"] = ollama.AsyncClient(
        host="http://ollama.test:11434", transport=httpx.MockTransport(model.handle),
    )
    return provider


async def _stage(agent, tmp_path: Path, monkeypatch, github: _GitHub, *, churn: bool):
    """Mount ComputerUse and GitHub as on the host, and stage the eviction order.

    With ``churn``, GitHub is already explored and a remote owner is mounted
    before it, with three slots of headroom. ComputerUse's mount then evicts
    the remote owner, and its remount evicts GitHub, as on 2026-12-26.
    """
    from kestrel_sovereign.features.computer_use.feature import ComputerUseFeature
    from kestrel_sovereign.features.security.permissions import PermissionLevel
    from kestrel_sovereign.features.subagent_dispatch import ensure_subagent_dispatch

    (tmp_path / "proj").mkdir()
    notes = tmp_path / "proj" / "notes.md"
    notes.write_text(NOTES)
    agent.privacy_agent._privacy_config.computer_access = True
    agent.granted_capabilities = frozenset({
        "shell_execution_sandboxed", "shell_execution_host", "filesystem_read", "filesystem_write",
    })
    computer_use = ComputerUseFeature(agent)
    computer_use._cfg = _f137_config(tmp_path)
    await agent._register_feature(computer_use)
    feature = ensure_subagent_dispatch(_github_feature(github))(agent)
    await agent._register_feature(feature)
    store = agent.features["SecurityFeature"].permission_store
    for owner, tool_name in (
        ("ComputerUseFeature", "computer_use"), ("ComputerUseFeature", "fs_read"),
        ("GitHubFeature", "github"), ("GitHubFeature", "get_github_issue_comments"),
        ("GitHubFeature", "add_github_issue_comment"),
    ):
        await store.set_permission(owner, tool_name, PermissionLevel.ALLOW, operator_edit=True)
    remount = None
    if churn:
        agent.register_dynamic_tools(REMOTE_OWNER, _remote_tools(18))
        agent._register_explored_feature_tools(feature)
        monkeypatch.setattr(agent, "MAX_DIRECT_TOOLS", len(agent._direct_tools) + 3)
        remount = _RemoteRemount(agent)
    return str(notes), remount


def _install_model(agent, monkeypatch, model: _Model):
    service = agent.llm_service
    provider = _ollama_route(agent, model)
    monkeypatch.setattr(service, "providers", [provider])
    monkeypatch.setattr(service, "config", {**(service.config or {}),
                                            "route_priority": [provider["name"]]})
    monkeypatch.setattr(service, "_mandate_preference", {})


async def _journal(agent):
    database = agent.tool_effect_store.database
    claims = await database.fetchall("SELECT claim_id, attempt_id, state FROM tool_effect_claims")
    operations = await database.fetchall(
        "SELECT attempt_id, state, latched FROM tool_effect_operations")
    return claims, operations


async def _invoke(agent, *, request_id: str):
    async with _invoke_client(agent) as client:
        return await client.post("/api/agent/invoke", json={
            "input": "read the notes, then handle the issue comments",
            "session_id": "churn-4712", "request_id": request_id,
        })


@pytest.mark.parametrize("churn", [False, True], ids=["steady", "remount-mid-dispatch"])
async def test_computer_use_read_then_github_read_continues_the_turn(tmp_path, monkeypatch, churn):
    github = _GitHub()
    async with booted_agent(tmp_path / "agent", name="Churn4712", provenance="test:4712",
                            features=set()) as agent:
        notes, remount = await _stage(agent, tmp_path, monkeypatch, github, churn=churn)
        model = _Model(notes, ("get_github_issue_comments", {"repo": REPO, "issue_number": ISSUE}),
                       after_github_tool=remount)
        _install_model(agent, monkeypatch, model)

        response = await _invoke(agent, request_id="churn-4712-read")
        claims, operations = await _journal(agent)

    assert response.status_code == 200, response.text
    assert response.json()["response"] == "Both steps are done."
    # The parent ran its next model step after the GitHub subagent returned.
    assert model.orchestrator_calls == 2
    assert github.requests == [("GET", f"/repos/{REPO}/issues/{ISSUE}/comments")]
    assert sorted(state for _, _, state in claims) == ["RETURNED_OK", "RETURNED_OK"]
    assert [(state, latched) for _, state, latched in operations] == [("CLOSED", 0)]
    if churn:
        # The remount really happened inside the GitHub dispatch, and evicted it.
        before, after = remount.generations
        assert after != before and remount.github_evicted


@pytest.mark.parametrize("churn", [False, True], ids=["steady", "remount-during-write"])
async def test_confirmed_github_comment_settles_once_and_the_turn_continues(
    tmp_path, monkeypatch, churn,
):
    github = _GitHub()
    async with booted_agent(tmp_path / "agent", name="Churn4712", provenance="test:4712",
                            features=set()) as agent:
        notes, remount = await _stage(agent, tmp_path, monkeypatch, github, churn=churn)
        # The second 2026-12-26 turn: the remount landed while the write ran.
        github.on_post = remount
        model = _Model(notes, ("add_github_issue_comment",
                               {"repo": REPO, "issue_number": ISSUE, "body": COMMENT}))
        _install_model(agent, monkeypatch, model)

        response = await _invoke(agent, request_id="churn-4712-write")
        claims, operations = await _journal(agent)

    assert response.status_code == 200, response.text
    assert model.orchestrator_calls == 2
    assert github.count("POST") == 1
    assert sorted(state for _, _, state in claims) == ["RETURNED_OK", "RETURNED_OK"]
    assert [(state, latched) for _, state, latched in operations] == [("CLOSED", 0)]
    if churn:
        before, after = remount.generations
        assert after != before and remount.github_evicted


async def test_genuinely_uncertain_comment_still_ends_502_and_is_not_repeated(
    tmp_path, monkeypatch, caplog,
):
    """The negative control: a write whose answer was lost keeps today's fence."""
    caplog.set_level(logging.ERROR, logger="kestrel_sovereign.endpoints.agent")
    github = _GitHub()
    github.lose_post_response = True
    async with booted_agent(tmp_path / "agent", name="Churn4712", provenance="test:4712",
                            features=set()) as agent:
        notes, _ = await _stage(agent, tmp_path, monkeypatch, github, churn=False)
        model = _Model(notes, ("add_github_issue_comment",
                               {"repo": REPO, "issue_number": ISSUE, "body": COMMENT}))
        _install_model(agent, monkeypatch, model)

        first = await _invoke(agent, request_id="churn-4712-uncertain")
        claims, operations = await _journal(agent)
        replay = await _invoke(agent, request_id="churn-4712-uncertain")
        replay_claims, _ = await _journal(agent)

    # The client contract is unchanged.
    assert first.status_code == 502
    assert first.json()["error"]["code"] == "tool_effect_outcome_unconfirmed"
    assert first.json()["detail"] == (
        "The tool outcome is uncertain. Reconcile before sending another operation."
    )
    # The turn stopped at the uncertain write: no further model step.
    assert model.orchestrator_calls == 1
    assert sorted(state for _, _, state in claims) == ["RETURNED_OK", "UNCONFIRMED"]
    [(attempt_id, state, latched)] = operations
    assert (state, latched) == ("CLOSED", 1)
    # Replaying the same request reconciles instead of writing again.
    assert replay.status_code == 409
    assert replay.json()["error"]["code"] == "tool_effect_reconciliation_required"
    assert github.count("POST") == 1
    assert replay_claims == claims

    ended = [r for r in caplog.records if r.getMessage().startswith("Agent invocation ended")]
    [record] = [r for r in ended if "ended tool_effect_outcome_unconfirmed:" in r.getMessage()]
    assert any("ended tool_effect_reconciliation_required:" in r.getMessage() for r in ended)
    logged = record.getMessage()
    [uncertain_claim] = [claim_id for claim_id, _, state in claims if state == "UNCONFIRMED"]
    # Which effect, where and why: the journal's own identifiers and classes.
    assert logged.startswith("Agent invocation ended tool_effect_outcome_unconfirmed: ")
    assert (f"[phase=claimed_effect attempt={attempt_id} claim={uncertain_claim} "
            f"claim_state=UNCONFIRMED tool={TOOL}]") in logged
    assert "httpx.ReadTimeout@" in logged
    assert record.exc_info is None
    # Nothing the caller, the tool or GitHub supplied.
    assert set(UUID.findall(logged)) == {attempt_id, uncertain_claim}
    without_ids = UUID.sub("<id>", logged)
    for content in (COMMENT, REPO, str(ISSUE), "response lost", NOTES.strip(),
                    str(tmp_path), "churn-4712-uncertain", "churn-4712"):
        assert content not in without_ids


async def test_an_unwrapped_uncertain_write_ends_502_and_the_journal_names_its_claim(
    tmp_path, monkeypatch, caplog,
):
    """#4712 review: an error the journal cannot wrap still has its claim named.

    The write's error already requires reconciliation, so the journal keeps it
    unwrapped and cannot attach the claim to it. The invoke line names its
    classes and raise site; the journal's close line, under the same request,
    names the claim, its state, the tool and the attempt.
    """
    caplog.set_level(logging.ERROR, logger="kestrel_sovereign.endpoints.agent")
    caplog.set_level(logging.ERROR, logger="kestrel_sovereign.tools.effect_journal")
    github = _GitHub()
    github.unknown_conflict_on_post = True
    async with booted_agent(tmp_path / "agent", name="Churn4712", provenance="test:4712",
                            features=set()) as agent:
        notes, _ = await _stage(agent, tmp_path, monkeypatch, github, churn=False)
        model = _Model(notes, ("add_github_issue_comment",
                               {"repo": REPO, "issue_number": ISSUE, "body": COMMENT}))
        _install_model(agent, monkeypatch, model)

        response = await _invoke(agent, request_id="churn-4712-unwrapped")
        claims, operations = await _journal(agent)

    assert response.status_code == 502, response.text
    assert response.json()["error"]["code"] == "tool_effect_outcome_unconfirmed"
    assert model.orchestrator_calls == 1 and github.count("POST") == 1
    [(attempt_id, state, latched)] = operations
    assert (state, latched) == ("CLOSED", 1)
    [uncertain_claim] = [claim_id for claim_id, _, state in claims if state == "UNCONFIRMED"]

    [invoke_line] = [r.getMessage() for r in caplog.records
                     if r.getMessage().startswith("Agent invocation ended")]
    assert invoke_line.startswith("Agent invocation ended tool_effect_outcome_unconfirmed: ")
    assert ("kestrel_sdk.resources.ResourceConflict"
            "@tests.unit.test_tool_effect_subagent_registry_churn._GitHub.handle:") in invoke_line
    assert "<- kestrel_sdk.resources.ResourceOutcomeUnknown@?" in invoke_line
    [journal_line] = [r.getMessage() for r in caplog.records
                      if r.name == "kestrel_sovereign.tools.effect_journal"]
    assert journal_line == (
        "Tool-effect attempt ended on an original terminal with uncertain effects: "
        f"phase=claimed_effect attempt={attempt_id} claim={uncertain_claim} "
        f"claim_state=UNCONFIRMED tool={TOOL}")
    logged = " ".join([invoke_line, journal_line])
    assert "PRIVATE" not in logged and COMMENT not in logged and REPO not in logged


async def test_the_invoke_502_survives_a_carrier_whose_attribute_hooks_raise(
    tmp_path, monkeypatch, caplog,
):
    """#4712 review: the cause description runs between classifying and raising
    the 502, so it must not run a hook that classification avoided.

    No real turn can deliver such a carrier: ``contextlib.ExitStack`` reads
    ``__traceback__`` as it unwinds. So the agent call raises it directly.
    The hook is disarmed once the request returns, so that a regression fails
    as this assertion rather than inside pytest's own report of the carrier.
    """
    armed = True

    class HookedOutcomeConflict(ResourceConflict):
        @property
        def __traceback__(self):
            if armed:
                raise RuntimeError("PRIVATE application traceback hook ran")
            return BaseException.__traceback__.__get__(self, type(self))

        @__traceback__.setter
        def __traceback__(self, value):
            BaseException.__traceback__.__set__(self, value)

    caplog.set_level(logging.ERROR, logger="kestrel_sovereign.endpoints.agent")
    async with booted_agent(tmp_path / "agent", name="Churn4712", provenance="test:4712",
                            features=set()) as agent:
        async def uncertain(*_args, **_kwargs):
            raise HookedOutcomeConflict("PRIVATE conflict") from ResourceOutcomeUnknown(
                "PRIVATE outcome unknown")

        monkeypatch.setattr(agent, "process_input", uncertain)
        try:
            response = await _invoke(agent, request_id="churn-4712-hooked")
        except RuntimeError as escaped:
            response = escaped
        finally:
            armed = False

    assert not isinstance(response, RuntimeError), (
        "Describing the cause ran an application hook and replaced the 502")
    assert response.status_code == 502, response.text
    assert response.json()["error"]["code"] == "tool_effect_outcome_unconfirmed"
    [invoke_line] = [r.getMessage() for r in caplog.records
                     if r.getMessage().startswith("Agent invocation ended")]
    prefix = "tests.unit.test_tool_effect_subagent_registry_churn."
    local = f"{prefix}test_the_invoke_502_survives_a_carrier_whose_attribute_hooks_raise.<locals>."
    assert f"{local}HookedOutcomeConflict@{local}uncertain:" in invoke_line
    assert "PRIVATE" not in invoke_line
