"""#3552: one gate decides whether a generation becomes an answer.

``judge_generation`` accepts a generation only on positive evidence that it
finished: the provider's terminal stop reason is a natural end. A stop at an
output cap, an unknown or missing stop reason, a provider timeout, the
orchestrator's inactivity bound and a Stop are all failed attempts.

The first part of this file pins the decision itself. The second reads the
code of every registered answer path (``ANSWER_PATHS``) and checks it reaches
the gate, and that no model call the package makes through an LLM service
reference sits on an unregistered one.
The third is the table the ruling asked for: every path a turn's answer can
take x every way a generation can end. Each case drives a real agent on real
storage through the real LLM service and real Ollama adapters, whose daemon
is an in-process HTTP handler; only what the daemon answers is scripted.
Whatever the path, a generation that did not end naturally is never recorded
as (part of) an answer, a tool batch that already ran is recorded as its fixed
checkpoint, and the turn lock is released. A natural end is the answer.
"""

from __future__ import annotations

import ast
import asyncio
import gc
import importlib
import inspect
import json
import pathlib
import re
import textwrap
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Optional

import httpx
import pytest

from kestrel_sovereign.agent import orchestrator_engine as oe
from kestrel_sovereign.agent.streaming import (
    INCOMPLETE_GENERATION_TOOL_BATCH_CHECKPOINT,
    STRICT_AUDIT_CANCELLED_TOOL_BATCH_CHECKPOINT,
)
from kestrel_sovereign.llm.adapter import LLMResponse
from kestrel_sovereign.llm.generation_gate import (
    ANSWER_PATHS,
    NATURAL_STOP_REASONS,
    AnswerPath,
    GenerationCancelledError,
    NoCompletionEvidenceError,
    UnfinishedStopError,
    failure_summary,
    first_unfinished_attempt,
    judge_generation,
)
from kestrel_sovereign.llm.output_ceiling import (
    IncompleteGenerationError,
    OutputCapReachedError,
    attach_stop_reason,
)
from tests.shared.booted_agent import booted_agent


# --------------------------------------------------------------------------
# The decision
# --------------------------------------------------------------------------


def _ended(stop_reason: Optional[str]) -> LLMResponse:
    return attach_stop_reason(LLMResponse(content="text"), stop_reason)


@pytest.mark.parametrize("stop_reason", sorted(NATURAL_STOP_REASONS))
def test_a_natural_end_is_accepted(stop_reason):
    assert judge_generation(_ended(stop_reason), provider="p", model="m") is None


@pytest.mark.parametrize("stop_reason", [
    "max_tokens", "length", "MAX_TOKENS", "model_context_window_exceeded",
])
def test_a_stop_at_an_output_limit_is_a_failed_attempt(stop_reason):
    failure = judge_generation(_ended(stop_reason), provider="p", model="m")
    assert isinstance(failure, OutputCapReachedError)
    assert failure.stop_reason == stop_reason
    assert failure_summary(failure) == "stopped at its output limit"


@pytest.mark.parametrize("stop_reason", [
    "refusal", "pause_turn", "SAFETY", "content_filter", "interrupted",
    "unload", "a-reason-nobody-has-invented-yet",
])
def test_any_other_stop_reason_is_a_failed_attempt(stop_reason):
    failure = judge_generation(_ended(stop_reason), provider="p", model="m")
    assert isinstance(failure, UnfinishedStopError)
    assert failure.stop_reason == stop_reason


@pytest.mark.parametrize("response", [
    None, "a bare string", LLMResponse(content="no stop reason"), _ended(""),
])
def test_no_evidence_is_a_failed_attempt(response):
    assert isinstance(
        judge_generation(response, provider="p", model="m"),
        NoCompletionEvidenceError,
    )


def test_a_stop_is_a_failed_attempt_even_after_a_natural_end():
    failure = judge_generation(_ended("stop"), cancelled=True)
    assert isinstance(failure, GenerationCancelledError)


def test_an_error_is_a_failed_attempt():
    plain = RuntimeError("HTTP 500 from the provider")
    assert judge_generation(error=plain) is plain
    assert failure_summary(plain) == "failed"

    cap = OutputCapReachedError(provider="ollama", model="m", cap=64)
    wrapper = RuntimeError("route failed")
    wrapper.__cause__ = cap
    assert judge_generation(error=wrapper) is cap
    assert failure_summary(wrapper) == "stopped at the output cap of 64 tokens"


def test_every_failure_is_an_incomplete_generation_but_a_plain_error():
    for failure in (
        judge_generation(_ended("length")),
        judge_generation(_ended("unload")),
        judge_generation(_ended(None)),
        judge_generation(cancelled=True),
    ):
        assert isinstance(failure, IncompleteGenerationError)


def test_an_aggregate_verdict_is_the_first_unfinished_attempt_whichever_came_last():
    cap = OutputCapReachedError(provider="ollama", model="m", cap=64)
    wrapped_cap = RuntimeError("route failed")
    wrapped_cap.__cause__ = cap
    routes = [RuntimeError("HTTP 500"), wrapped_cap, RuntimeError("HTTP 404")]

    assert first_unfinished_attempt(routes) is cap
    assert first_unfinished_attempt([RuntimeError("a"), RuntimeError("b")]) is None


# --------------------------------------------------------------------------
# The registry: every answer path reaches the gate
# --------------------------------------------------------------------------
#
# ``ANSWER_PATHS`` names every path by which a generation becomes a turn's
# answer or a completed-action checkpoint. These tests read the code itself:
# each registered path makes the calls it says reach the gate, each of those
# leads to ``judge_generation``, and every model call the package makes
# through an LLM service reference sits on a registered path, as one of that
# path's declared gates, or is declared here not to produce an answer.

#: Model calls that produce no turn answer and no completed-action
#: checkpoint, by ``module:Qualified.function``, and why. The answer gate does
#: not govern them (#3573 reviews their own completion handling). A new model
#: call that does produce an answer registers in ``ANSWER_PATHS`` instead.
NON_ANSWER_MODEL_CALLS = {
    "kestrel_sovereign.agent.context_manager:"
    "ContextManager.start_salvage_worker._llm_completion":
        "summarizes already-pruned history for durable salvage",
    "kestrel_sovereign.agent.conversation_manager:ConversationManager.compact_session":
        "a compaction summary of earlier turns",
    "kestrel_sovereign.agent.conversation_manager:ConversationManager.summarize_messages":
        "a summary of earlier turns",
    "kestrel_sovereign.agent.memory_manager:MemoryManager._summarize_chunk":
        "a memory chunk's summary",
    "kestrel_sovereign.bootstrap.service:BootstrapService.generate_soul_md":
        "writes SOUL.md once discovery completes; it is not a reply",
    "kestrel_sovereign.features.base:Feature.execute_as_subagent":
        "a feature subagent's result is a tool result the turn's next model "
        "call reads, not the turn's answer",
    "kestrel_sovereign.features.base:Feature._handle_feature_tool_calls":
        "a feature subagent's tool loop (see execute_as_subagent)",
    "kestrel_sovereign.features.base:Feature._repair_subagent_premature_yield":
        "a feature subagent's repair (see execute_as_subagent)",
    "kestrel_sovereign.features.consent.feature:ConsentFeature._generate_consent":
        "the agent's view recorded on a consent request",
    "kestrel_sovereign.features.context.feature:ContextFeature.recursive_query":
        "a context tool's result",
    "kestrel_sovereign.features.memory.reflection_hook:"
    "ReflectionSleepHook._attest_application":
        "a sleep-time attestation over retrieved memories",
    "kestrel_sovereign.storage.memory_answerability:LLMAnswerabilityGate._judge":
        "a retrieval filter's decision",
}

#: The LLM service's generation calls.
_MODEL_CALLS = frozenset({
    "generate", "generate_stream", "generate_with_messages", "get_response",
    "get_response_with_model", "stream_with_messages",
    "stream_with_tool_detection",
})

_PACKAGE = pathlib.Path(__file__).resolve().parents[2] / "kestrel_sovereign"


def _qualname(path: AnswerPath) -> str:
    return path.function.split(":", 1)[1]


def _short_name(path: AnswerPath) -> str:
    return _qualname(path).rsplit(".", 1)[-1]


def _resolve(path: AnswerPath) -> Callable[..., Any]:
    module_name, qualname = path.function.split(":", 1)
    target: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        target = getattr(target, part)
    return inspect.unwrap(target)


def _called_name(call: ast.Call) -> Optional[str]:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _parse_gate(gate: str) -> tuple:
    """``(name, keyword or None, number of calls)`` of a declared gate."""
    match = re.fullmatch(r"(\w+)(?:\((\w+)=True\))?(?:\*(\d+))?", gate)
    assert match, f"malformed gate {gate!r}"
    return match.group(1), match.group(2), int(match.group(3) or 1)


def _function_calls(path: AnswerPath) -> tuple:
    """Every call in ``path``'s function, and the names it calls anywhere.

    Each call comes as ``(call, discarded, nested)``: ``discarded`` when the
    call is a statement of its own, so its result is dropped, and ``nested``
    the names of the functions defined inside ``path``'s that it sits in.
    """
    root = ast.parse(textwrap.dedent(inspect.getsource(_resolve(path)))).body[0]
    calls: List[tuple] = []

    def visit(node: ast.AST, nested: tuple) -> None:
        for child in ast.iter_child_nodes(node):
            inner = nested
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = nested + (child.name,)
            if isinstance(child, ast.Call):
                calls.append((child, isinstance(node, ast.Expr), nested))
            visit(child, inner)

    visit(root, ())
    called = {_called_name(call) for call, _, _ in calls}
    return calls, called


def test_every_answer_path_resolves_and_is_registered_once():
    names = [path.name for path in ANSWER_PATHS]
    functions = [path.function for path in ANSWER_PATHS]
    short_names = [_short_name(path) for path in ANSWER_PATHS]
    assert len(set(names)) == len(names)
    assert len(set(functions)) == len(functions)
    # A gate names another path's function by its name alone.
    assert len(set(short_names)) == len(short_names)
    for path in ANSWER_PATHS:
        assert callable(_resolve(path)), path
        assert path.gates, path
        gate_names = [_parse_gate(gate)[0] for gate in path.gates]
        assert len(set(gate_names)) == len(gate_names), path


@pytest.mark.parametrize("path", ANSWER_PATHS, ids=lambda path: path.name)
def test_every_answer_path_makes_the_calls_that_reach_the_gate(path):
    calls, called = _function_calls(path)
    registered = {_short_name(other) for other in ANSWER_PATHS}
    where = f"{path.name} ({path.function})"
    for gate in path.gates:
        name, keyword, count = _parse_gate(gate)
        assert name == "judge_generation" or name in registered, (
            f"{where}: {name} is neither the gate nor a registered path"
        )
        made = [entry for entry in calls if _called_name(entry[0]) == name]
        # One call per place the function's answer can come from: a place
        # added without its gate shows up as a count that no longer matches.
        assert len(made) == count, (
            f"{where} calls {name} {len(made)} times; its registration "
            f"declares {count}"
        )
        for call, discarded, nested in made:
            line = f"{where}, line {call.lineno}"
            # A gate call inside a function that is never called gates nothing.
            assert set(nested) <= called, f"{line}: {name} sits in an uncalled function"
            if keyword is not None:
                passed = {kw.arg: kw.value for kw in call.keywords}
                value = passed.get(keyword)
                assert isinstance(value, ast.Constant) and value.value is True, (
                    f"{line}: a call to {name} does not pass {keyword}=True"
                )
            if name == "judge_generation":
                # The gate returns its verdict rather than raising it.
                assert not discarded, f"{line}: judge_generation's verdict is dropped"


def test_every_answer_path_leads_to_the_gate():
    by_name = {_short_name(path): path for path in ANSWER_PATHS}

    def reaches(name: str, seen: frozenset) -> bool:
        if name == "judge_generation":
            return True
        if name in seen or name not in by_name:
            return False
        return any(
            reaches(_parse_gate(gate)[0], seen | {name})
            for gate in by_name[name].gates
        )

    unreached = [path.name for path in ANSWER_PATHS if not reaches(_short_name(path), frozenset())]
    assert not unreached, unreached


def _is_llm_service(expr: ast.AST, aliases: frozenset) -> bool:
    """Whether ``expr`` is an LLM service reference: an ``llm_service`` name
    or attribute (``self._llm_service`` too), or a local alias of one."""
    if isinstance(expr, ast.Name):
        return expr.id.endswith("llm_service") or expr.id in aliases
    if isinstance(expr, ast.Attribute):
        return expr.attr.endswith("llm_service")
    return False


def _model_call_sites() -> List[tuple]:
    """``(module:qualname of the enclosing function, generation call, line)``
    for every generation call the package makes through an LLM service
    reference."""
    sites = []
    for source in sorted(_PACKAGE.rglob("*.py")):
        module = ".".join(source.relative_to(_PACKAGE.parent).with_suffix("").parts)
        tree = ast.parse(source.read_text(encoding="utf-8"))

        def visit(node: ast.AST, scope: List[str], aliases: frozenset) -> None:
            for child in ast.iter_child_nodes(node):
                inner, inner_aliases = scope, aliases
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    inner = scope + [child.name]
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # ``llm = self.llm_service`` and the like.
                    inner_aliases = aliases | {
                        target.id
                        for assign in ast.walk(child)
                        if isinstance(assign, ast.Assign)
                        and _is_llm_service(assign.value, aliases)
                        for target in assign.targets
                        if isinstance(target, ast.Name)
                    }
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr in _MODEL_CALLS
                    and _is_llm_service(child.func.value, aliases)
                ):
                    sites.append(
                        (f"{module}:{'.'.join(scope)}", child.func.attr, child.lineno)
                    )
                visit(child, inner, inner_aliases)

        visit(tree, [], frozenset())
    return sites


def test_every_model_call_is_on_an_answer_path_or_declared_not_to_be_one():
    gates_of = {
        path.function: {_parse_gate(gate)[0] for gate in path.gates}
        for path in ANSWER_PATHS
    }

    def on_answer_path(site: str, api: str) -> bool:
        # The registered function the call sits in (or in a function nested
        # in it) must declare that very call as a gate: an extra, ungated
        # model call on an answer path is as unaccounted as one off it.
        module, qualname = site.split(":", 1)
        parts = qualname.split(".")
        for end in range(1, len(parts) + 1):
            gates = gates_of.get(f"{module}:{'.'.join(parts[:end])}")
            if gates is not None:
                return api in gates
        return False

    sites = _model_call_sites()
    assert sites, "the scan found no model calls at all"
    unaccounted = [
        f"{site} -> {api} (line {line})" for site, api, line in sites
        if not on_answer_path(site, api) and site not in NON_ANSWER_MODEL_CALLS
    ]
    assert not unaccounted, (
        "model calls on no registered answer path: register the path in "
        "kestrel_sovereign.llm.generation_gate.ANSWER_PATHS, or declare in "
        f"NON_ANSWER_MODEL_CALLS why it produces no answer: {unaccounted}"
    )
    stale = set(NON_ANSWER_MODEL_CALLS) - {site for site, _, _ in sites}
    assert not stale, f"declared non-answer model calls that no longer exist: {stale}"


# --------------------------------------------------------------------------
# The table: every path x every way a generation ends
# --------------------------------------------------------------------------

#: The inactivity bound, shrunk so a silent provider trips it quickly. Only
#: the cases that need it run under it (:func:`_bound_for`): a short bound also
#: trips on a provider that answers at once whenever a loaded test host stalls
#: the event loop for longer, so every other case keeps a bound it cannot reach.
#: For the same reason it applies only from the generation under test: the
#: calls before it answer at once too, and under the short bound a stalled
#: loop abandoned one, so the turn never reached its repair (#3669).
TURN_BOUND = 1.0
#: How long a ``watchdog`` case's calls before the generation under test are
#: silent: longer than the short bound, as a loaded host made one of them.
#: Only the generation's own bound may end the turn.
STALL = TURN_BOUND * 1.5
#: The inactivity bound of every case that does not need the short one.
UNREACHED_BOUND = 60.0
#: How long a turn may take to end once Stop lands. Stop is polled every
#: 0.1 s; a turn that waits on its silent provider instead never ends before
#: the bound.
STOP_GRACE = 10.0
#: A model no discovery has described, so the service passes the turn's tools.
MODEL = "kestrel-gate-local:1b"
#: The generation under test, in two streamed pieces.
PIECES = ("PARTIAL ", "ANSWER")
TEXT = "".join(PIECES)
#: What another route answers, complete, when the service falls back to it.
FALLBACK = "FALLBACK REPLY"
#: What ``/api/agent/invoke`` answers for a stopped turn.
STOPPED = "Request stopped during execution."

CAUSES = ("natural", "cap", "unknown", "missing", "timeout", "watchdog", "cancel")

#: How the generation under test ends, as the daemon reports it.
_DONE_REASON = {"natural": "stop", "cap": "length", "unknown": "unload"}

PATHS = (
    # A streamed turn (the chat UI): its first call is the generation.
    "stream_first",
    # A streamed turn whose first call ran a tool: the follow-up is.
    "stream_follow_up",
    # A streamed turn on two routes: the first streams part of the
    # generation, the second would answer if the service fell back.
    "stream_fallback",
    # ``POST /api/agent/invoke`` (non-streaming): its first call.
    "invoke_first",
    # ``/api/agent/invoke`` after a tool ran: the follow-up.
    "invoke_follow_up",
    # ``/api/agent/invoke`` on two routes, the second answering completely.
    "invoke_fallback",
    # ``/api/agent/invoke`` after a tool ran, on two routes that both fail:
    # the turn sees the service's aggregate of their errors.
    "invoke_aggregate",
    # ``/api/agent/invoke`` whose first call writes a tool call as text: the
    # premature-yield repair is.
    "invoke_repair",
    # A streamed turn whose follow-up, after a tool ran, writes a tool call as
    # text: the repair of that follow-up is.
    "stream_repair",
)

#: Paths on which a tool runs before the generation under test.
TOOL_RAN = ("stream_follow_up", "invoke_follow_up", "invoke_aggregate", "stream_repair")
#: Paths on which the generation under test is a premature-yield repair.
REPAIRED = ("invoke_repair", "stream_repair")
#: A model reply that writes a tool call as text: it executed nothing, so the
#: turn asks the model once more (``_repair_premature_turn_yield``).
MARKUP = '<function_calls><invoke name="state_of_mind"></invoke></function_calls>'


def _generation_is_first(path: str) -> bool:
    """Whether the turn's first model call is the generation under test."""
    return path not in TOOL_RAN and path not in REPAIRED


def _bound_for(cause: str) -> float:
    """The inactivity bound a table case runs under.

    Only ``watchdog`` tests the bound. A Stop never waits for it: the Ollama
    adapter abandons a call its cancel token ends, on every path, so a Stop
    on a provider that has sent nothing ends the turn at once.
    """
    if cause == "watchdog":
        return TURN_BOUND
    return UNREACHED_BOUND


class _Body(httpx.AsyncByteStream):
    """A daemon response body: silence for ``delay``, ``chunks``, then how it
    ends (``tail``)."""

    def __init__(self, chunks: List[bytes], tail: Any = None, delay: float = 0.0) -> None:
        self._chunks = chunks
        self._tail = tail
        self._delay = delay

    async def __aiter__(self):
        if self._delay:
            await asyncio.sleep(self._delay)
        for chunk in self._chunks:
            yield chunk
        if self._tail == "hang":
            await asyncio.Event().wait()
        elif isinstance(self._tail, BaseException):
            raise self._tail

    async def aclose(self) -> None:
        return None


def _final(done_reason: Optional[str], content: str = "") -> Dict[str, Any]:
    reply: Dict[str, Any] = {
        "model": MODEL,
        "message": {"role": "assistant", "content": content},
        "done": True,
        "prompt_eval_count": 11,
        "eval_count": 7,
    }
    if done_reason is not None:
        reply["done_reason"] = done_reason
    return reply


def _line(payload: Dict[str, Any]) -> bytes:
    return (json.dumps(payload) + "\n").encode()


def _respond(body: _Body) -> httpx.Response:
    return httpx.Response(
        200, headers={"content-type": "application/x-ndjson"}, stream=body,
    )


def _complete(content: str, *, streamed: bool) -> httpx.Response:
    if streamed:
        return _respond(_Body([
            _line({"model": MODEL, "message": {"role": "assistant", "content": content},
                   "done": False}),
            _line(_final("stop")),
        ]))
    return _respond(_Body([_line(_final("stop", content))]))


def _tool_call(delay: float = 0.0) -> httpx.Response:
    reply = _final("stop")
    reply["message"]["tool_calls"] = [
        {"function": {"name": "state_of_mind", "arguments": {}}}
    ]
    return _respond(_Body([_line(reply)], delay=delay))


def _ending(cause: str, *, streamed: bool, stop: Callable[[], None]) -> httpx.Response:
    """The generation under test, ending by ``cause``."""
    if cause == "cancel":
        # Stop lands while the response is arriving.
        stop()
    if streamed:
        chunks = [
            _line({"model": MODEL, "message": {"role": "assistant", "content": piece},
                   "done": False})
            for piece in PIECES
        ]
        content = ""
    else:
        chunks = []
        content = TEXT
    if cause == "timeout":
        return _respond(_Body(chunks, httpx.ReadTimeout("provider read timed out")))
    if cause == "watchdog":
        return _respond(_Body(chunks, "hang"))
    if cause == "cancel":
        # A non-streaming call is cancelled while it waits; a stream delivers
        # its pieces and a natural end, which the Stop must still overrule.
        if not streamed:
            return _respond(_Body(chunks, "hang"))
        return _respond(_Body(chunks + [_line(_final("stop"))]))
    return _respond(_Body(chunks + [_line(_final(_DONE_REASON.get(cause), content))]))


class _Daemon:
    """One route's Ollama daemon. ``answer(body)`` decides each chat reply."""

    def __init__(self, answer: Callable[[Dict[str, Any]], httpx.Response]) -> None:
        self.answer = answer
        self.chats: List[Dict[str, Any]] = []

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/chat":
            # Retrieval embeds the turn on the same route; this daemon is
            # chat-only, as a local install without an embedding model is.
            return httpx.Response(404, json={"error": "model not found"})
        body = json.loads(request.content)
        self.chats.append(body)
        return self.answer(body)


def _route(agent, name: str, daemon: _Daemon) -> dict:
    """A real Ollama route, built as the registry builds one."""
    import ollama

    from kestrel_sovereign.llm.provider_registry import ProviderRegistry

    info = ProviderRegistry({})._build_route(
        "ollama", name, {"is_cloud": False},
        {"adapter": "OllamaAdapter", "host": "http://ollama.test:11434",
         "model": MODEL, "max_output_tokens": 64},
    )
    [provider] = agent.llm_service._convert_providers_format([info])
    provider["client"] = ollama.AsyncClient(
        host="http://ollama.test:11434",
        transport=httpx.MockTransport(daemon.handle),
    )
    return provider


@asynccontextmanager
async def _booted_agent(tmp_path):
    """A real agent on real storage; only the daemons are scripted. Beyond
    the mandatory features it loads only the one whose tool the turns call,
    so an installed optional package adds no model call of its own."""
    from kestrel_sovereign.storage.db import sqlite
    with pytest.MonkeyPatch.context() as cleanup:
        # A measured 2.3MiB usage-WAL close exceeded 1.01s in the full suite.
        # Generation/Stop semantics do not benchmark checkpoint/fsync speed.
        # Reserve finite native fixture cleanup, restoring the production
        # default and leaving dedicated deadline tests completely unchanged.
        cleanup.setattr(sqlite, "AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S",
            max(5.0, sqlite.AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S))
        async with booted_agent(
            tmp_path, name="Gate", provenance="test:generation_gate",
            features={"StateOfMindFeature"},
        ) as agent:
            # Keep the outer lifecycle budget coherent with this fixture's
            # native close reservation. Otherwise the larger storage floor
            # consumes the entire default five-second shutdown and gives the
            # LLM/client prefix zero time, cancelling its original closers.
            from kestrel_sovereign.testing.native_shutdown_budget import reserve_native_shutdown_budget

            reserve_native_shutdown_budget(agent, cleanup)
            # Keep cold migrations outside the generation's own watchdog.
            await agent.llm_service._ensure_db_initialized()
            yield agent


@pytest.mark.asyncio
async def test_generation_fixture_opens_usage_database_before_timed_calls(tmp_path):
    """The generation watchdog must not race unrelated usage-DB migrations."""
    from kestrel_sovereign.storage.db import sqlite
    from kestrel_sovereign import kestrel_agent as ka
    original_cleanup_budget = sqlite.AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S
    original_outer = ka.SHUTDOWN_TIMEOUT
    original_internal = ka.KESTREL_AGENT_SHUTDOWN_TIMEOUT_S
    async with _booted_agent(tmp_path) as agent:
        assert sqlite.AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S == max(5.0, original_cleanup_budget)
        required_tail = agent._durable_tail_minimum_budget(
            ka._minimum_storage_close_timeout(agent.storage),
            ka._minimum_storage_potential_preclose_timeout(agent.storage),
        )
        prefix, reserve = ka._resolve_shutdown_budget(required_tail)
        assert prefix >= max(float(original_outer), original_internal)
        assert reserve >= required_tail
        service = agent.llm_service
        assert service._db_initialized and service._usage_db is not None, (
            "generation fixture handed a cold usage database to a timed call"
        )
        assert await service._usage_db.fetchval("SELECT COUNT(*) FROM model_usage") == 0
    assert sqlite.AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S == original_cleanup_budget
    assert ka.SHUTDOWN_TIMEOUT == original_outer
    assert ka.KESTREL_AGENT_SHUTDOWN_TIMEOUT_S == original_internal
    assert all(task is None for task in service._llm_close_tasks.values())


@asynccontextmanager
async def _invoke_client(agent):
    """``/api/agent/invoke`` served for ``agent`` on the test's own loop."""
    from fastapi import FastAPI

    from kestrel_sovereign.api_errors import register_api_error_handlers
    from kestrel_sovereign.endpoints.agent import router
    from kestrel_sovereign.rate_limit import limiter

    app = FastAPI()
    app.state.limiter = limiter
    app.state.agent = agent
    app.include_router(router)
    register_api_error_handlers(app)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test",
    ) as client:
        yield client


async def _assistant_rows(agent, session_id: str) -> List[str]:
    history = await agent.privacy_agent.get_conversation_history(
        limit=50, session_id=session_id,
    )
    return [row["content"] for row in history if row.get("role") == "assistant"]


def _conversation_holder(agent):
    from kestrel_sdk.signals import ResourceLock

    return agent._get_lock_manager().holder(ResourceLock.CONVERSATION)


def _is_repair(body: Dict[str, Any]) -> bool:
    """Whether a chat is the turn's premature-yield repair."""
    return any(
        message.get("role") == "assistant" and message.get("content") == MARKUP
        for message in body["messages"]
    )


def _answers(
    path: str,
    cause: str,
    stop: Callable[[], None],
    bound_the_generation: Callable[[], None],
):
    """The daemon answers for route A (and B, on two-route paths).

    ``bound_the_generation`` is called as route A answers the last call
    before the generation under test, so the next call is the first to run
    under the case's bound. On a path whose first call is the generation the
    test calls it before the turn (:func:`_generation_is_first`). In a
    ``watchdog`` case those earlier calls answer only after :data:`STALL`.
    """
    streamed = path == "stream_fallback"
    stall = STALL if cause == "watchdog" else 0.0

    def route_a(body: Dict[str, Any]) -> httpx.Response:
        if not _is_repair(body):
            if path in TOOL_RAN and body["messages"][-1]["role"] != "tool":
                if path not in REPAIRED:
                    bound_the_generation()
                return _tool_call(delay=stall)
            if path in REPAIRED:
                bound_the_generation()
                return _respond(_Body([_line(_final("stop", MARKUP))], delay=stall))
        return _ending(cause, streamed=streamed, stop=stop)

    def route_b(body: Dict[str, Any]) -> httpx.Response:
        if path == "invoke_aggregate":
            return httpx.Response(404, json={"error": f"model '{MODEL}' not found"})
        return _complete(FALLBACK, streamed=streamed)

    return route_a, route_b


async def _run_turn(agent, path: str, session_id: str) -> Dict[str, Any]:
    """Drive one turn down ``path``; what the caller saw."""
    if path.startswith("stream"):
        chunks: List[Any] = []
        error: Optional[BaseException] = None
        try:
            async for chunk in agent.process_input_streaming(
                "Where do I work?", session_id=session_id, request_id=session_id,
            ):
                chunks.append(chunk)
        except Exception as exc:  # noqa: BLE001 - the outcome under test
            error = exc
        except asyncio.CancelledError as exc:
            # A model call Stop abandoned ends the stream with the cancellation
            # its adapter raised, which the console door reads as the stopped
            # end. A cancellation of this task itself is not one.
            if asyncio.current_task().cancelling():
                raise
            error = exc
        return {
            "ok": error is None,
            "stopped": isinstance(error, asyncio.CancelledError),
            "text": "".join(c for c in chunks if isinstance(c, str)),
            "error": error,
        }
    async with _invoke_client(agent) as client:
        response = await client.post(
            "/api/agent/invoke",
            json={"input": "Where do I work?", "session_id": session_id},
        )
    body = response.json()
    return {
        "ok": response.status_code == 200,
        "text": body.get("response") or "" if response.status_code == 200 else "",
        "status": response.status_code,
        "body": body,
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_process_rate_limiter")
@pytest.mark.parametrize("cause", CAUSES)
@pytest.mark.parametrize("path", PATHS)
async def test_only_a_natural_end_becomes_the_answer(tmp_path, monkeypatch, path, cause):
    monkeypatch.setattr(oe, "ORCHESTRATOR_TURN_TIMEOUT_SECS", UNREACHED_BOUND)

    def bound_the_generation() -> None:
        monkeypatch.setattr(oe, "ORCHESTRATOR_TURN_TIMEOUT_SECS", _bound_for(cause))

    # Retries of a transient provider error are not under test; without them
    # a provider timeout fails its attempt at once.
    from kestrel_sovereign.llm import ollama_adapter

    async def no_retry(func, *args, acquired_result_cleanup=None, **kwargs):
        from kestrel_sovereign.execution_custody import await_execution_work

        return await await_execution_work(
            None, lambda: func(*args, **kwargs),
            acquired_result_cleanup=acquired_result_cleanup,
        )

    monkeypatch.setattr(ollama_adapter, "with_retry", no_retry)

    session_id = f"gate-{path}-{cause}"
    async with _booted_agent(tmp_path) as agent:
        loop = asyncio.get_running_loop()
        stopped_at: List[float] = []

        def stop() -> None:
            stopped_at.append(loop.time())
            agent.cancel_current_request()

        route_a, route_b = _answers(
            path, cause, stop=stop, bound_the_generation=bound_the_generation,
        )
        daemon_a, daemon_b = _Daemon(route_a), _Daemon(route_b)
        service = agent.llm_service
        providers = [_route(agent, "local", daemon_a)]
        if path in ("stream_fallback", "invoke_fallback", "invoke_aggregate"):
            providers.append(_route(agent, "spare", daemon_b))
        monkeypatch.setattr(service, "providers", providers)
        monkeypatch.setattr(service, "config", {
            **(service.config or {}),
            "route_priority": [p["name"] for p in providers],
        })
        monkeypatch.setattr(service, "_mandate_preference", {})
        if path == "stream_fallback":
            # A model without tool support: the service streams its text.
            monkeypatch.setattr(
                service, "_check_model_tool_support",
                lambda providers, tools, model_override: None,
            )

        if cause == "watchdog":
            # Python 3.13 collects its oldest generation all at once, stopping
            # the event loop while it runs: up to 0.56 s on a laptop for the
            # garbage earlier tests leave in a worker. On CI runners the loop
            # stalled for 1.3 to 1.5 s before this case's first chunk, and its
            # one-second bound abandoned the provider as silent (#4040).
            # Collected now, no full collection falls due inside the turn.
            gc.collect()
        if _generation_is_first(path):
            bound_the_generation()
        started = loop.time()
        seen = await asyncio.wait_for(_run_turn(agent, path, session_id), 30)
        ended = loop.time()
        elapsed = ended - started
        rows = await _assistant_rows(agent, session_id)

        # The turn released its lock, and no provider held it longer than a
        # turn's own work (past the bound, for a silent one).
        assert _conversation_holder(agent) is None
        assert elapsed < TURN_BOUND + 20
        if path in REPAIRED:
            # The generation under test was the repair's.
            assert [_is_repair(chat) for chat in daemon_a.chats][-1:] == [True]

        if cause == "natural":
            assert seen["ok"], seen
            assert TEXT in seen["text"]
            assert rows and TEXT in rows[-1]
            assert not daemon_b.chats, "a route that answered was not the answer"
            return

        # Never accepted: no recorded row carries any of the generation. A
        # streamed turn showed its pieces live; a non-streaming caller is not
        # handed them at all.
        marker = PIECES[0].strip()
        assert not any(marker in row for row in rows), rows
        if path.startswith("invoke"):
            assert marker not in seen["text"], seen
        if path == "invoke_fallback" and cause in (
            "cap", "unknown", "missing", "timeout", "watchdog",
        ):
            # The failed route contributed nothing; the other route's
            # complete answer stands alone. A silent route is abandoned on its
            # own attempt's bound, so the call moves on to the other (#1968).
            assert seen["ok"] and seen["text"] == FALLBACK, seen
            assert rows == [FALLBACK]
            return
        if cause == "cancel":
            # A Stop ends the turn as stopped rather than as an error: a
            # stream just ends, or ends with the abandoned call's
            # cancellation; the invoke door answers its stop notice.
            if path.startswith("invoke"):
                assert seen["text"] == STOPPED, seen
            else:
                assert seen["ok"] or seen["stopped"], seen
            # It ended once Stop landed, not when its provider answered or
            # the inactivity bound tripped.
            assert stopped_at, "Stop never landed during the generation"
            assert ended - stopped_at[0] < STOP_GRACE, ended - stopped_at[0]
        else:
            assert not seen["ok"], seen
        if path == "stream_fallback":
            # Fallback cannot glue another route's answer onto the part
            # already streamed.
            assert not daemon_b.chats
            assert FALLBACK not in seen["text"]

        if path in TOOL_RAN:
            # The tool ran, so the turn records the fixed checkpoint of it.
            expected = (
                STRICT_AUDIT_CANCELLED_TOOL_BATCH_CHECKPOINT
                if cause == "cancel"
                else INCOMPLETE_GENERATION_TOOL_BATCH_CHECKPOINT
            )
            assert rows == [expected], rows
        else:
            assert all(row == "" for row in rows), rows


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_process_rate_limiter")
async def test_repair_watchdog_does_not_bound_the_successful_fixture_prelude(
    tmp_path, monkeypatch,
):
    original_handle = _Daemon.handle

    async def slow_initial_reply(daemon, request):
        if request.url.path == "/api/chat" and not _is_repair(json.loads(request.content)):
            # A finite IO delay, not CPU stress. The generation under test is
            # the subsequent silent repair, not this successful setup reply.
            await asyncio.sleep(TURN_BOUND + 0.1)
        return await original_handle(daemon, request)

    monkeypatch.setattr(_Daemon, "handle", slow_initial_reply)
    await test_only_a_natural_end_becomes_the_answer(
        tmp_path, monkeypatch, "invoke_repair", "watchdog",
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_process_rate_limiter")
async def test_a_route_that_fails_before_sending_anything_still_falls_back(
    tmp_path, monkeypatch,
):
    """Falling back is allowed while the failing route has sent nothing: the
    other route's answer then stands alone (#3552)."""
    monkeypatch.setattr(oe, "ORCHESTRATOR_TURN_TIMEOUT_SECS", UNREACHED_BOUND)
    async with _booted_agent(tmp_path) as agent:
        failing = _Daemon(lambda body: httpx.Response(
            404, json={"error": f"model '{MODEL}' not found"},
        ))
        answering = _Daemon(lambda body: _complete(FALLBACK, streamed=True))
        service = agent.llm_service
        providers = [_route(agent, "local", failing), _route(agent, "spare", answering)]
        monkeypatch.setattr(service, "providers", providers)
        monkeypatch.setattr(service, "config", {
            **(service.config or {}),
            "route_priority": ["ollama:local", "ollama:spare"],
        })
        monkeypatch.setattr(service, "_mandate_preference", {})
        monkeypatch.setattr(
            service, "_check_model_tool_support",
            lambda providers, tools, model_override: None,
        )

        seen = await asyncio.wait_for(_run_turn(agent, "stream_fallback", "fb"), 30)

        assert seen["ok"], seen
        assert seen["text"] == FALLBACK
        assert await _assistant_rows(agent, "fb") == [FALLBACK]
        assert failing.chats and answering.chats


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_process_rate_limiter")
@pytest.mark.parametrize("cause", ("natural", "cap", "unknown", "missing", "timeout"))
async def test_a_discovery_reply_becomes_the_answer_only_when_it_finished(
    tmp_path, monkeypatch, cause,
):
    """``bootstrap.discovery``: a new agent's discovery reply is the turn's
    answer only when it ended naturally. One that did not contributes nothing:
    discovery steps aside and the turn answers on its own."""
    from kestrel_sovereign.bootstrap import BootstrapState
    from kestrel_sovereign.llm import ollama_adapter

    async def no_retry(func, *args, acquired_result_cleanup=None, **kwargs):
        from kestrel_sovereign.execution_custody import await_execution_work

        return await await_execution_work(
            None, lambda: func(*args, **kwargs),
            acquired_result_cleanup=acquired_result_cleanup,
        )

    monkeypatch.setattr(ollama_adapter, "with_retry", no_retry)
    monkeypatch.setattr(oe, "ORCHESTRATOR_TURN_TIMEOUT_SECS", UNREACHED_BOUND)
    async with _booted_agent(tmp_path) as agent:
        await agent.bootstrap_service.set_bootstrap_state(BootstrapState.DISCOVERY)

        def answer(body: Dict[str, Any]) -> httpx.Response:
            if len(daemon.chats) == 1:
                return _ending(cause, streamed=False, stop=lambda: None)
            return _complete(FALLBACK, streamed=False)

        daemon = _Daemon(answer)
        service = agent.llm_service
        monkeypatch.setattr(service, "providers", [_route(agent, "local", daemon)])
        monkeypatch.setattr(service, "config", {
            **(service.config or {}), "route_priority": ["ollama:local"],
        })
        monkeypatch.setattr(service, "_mandate_preference", {})

        seen = await asyncio.wait_for(_run_turn(agent, "invoke_first", "disc"), 30)
        rows = await _assistant_rows(agent, "disc")

        assert seen["ok"], seen
        if cause == "natural":
            assert seen["text"] == TEXT
            assert rows[-1] == TEXT
            assert len(daemon.chats) == 1
            return
        assert seen["text"] == FALLBACK, seen
        assert not any(PIECES[0].strip() in row for row in rows), rows
        assert len(daemon.chats) == 2
        assert await agent.bootstrap_service.get_bootstrap_state() == BootstrapState.COMPLETE


# --------------------------------------------------------------------------
# A rejected response whose route ran a tool inside its call does not fall back
# --------------------------------------------------------------------------
#
# Some routes (the Codex app-server) run a turn's tools inside one model call,
# through the ``tool_executor`` the service hands the adapter, and report them
# as ``executed_tool_calls`` on the response. When the gate rejects such a
# response the tools may already have acted, so the call ends there rather
# than ask another route, which could act again. (A route that raises after
# its tools ran, and so returns no response, is #3574.)

#: The tool a route's call runs inline before its response is judged.
INLINE_TOOL = ("send_message", {"to": "operator"})


class _InlineToolAdapter:
    """One route's adapter. Its call first hands ``tool`` (name, args) to the
    executor when ``act``, and reports it on its response as Codex does; the
    response then ends by ``ending``: ``"answers"`` (a finished
    :data:`FALLBACK`), ``"unfinished"`` (a stop that is not a natural end) or
    ``"no_evidence"`` (no stop reason at all). Streamed, an unfinished call
    sends nothing but its terminal response."""

    def __init__(self, *, act: bool, ending: str, tool: tuple = INLINE_TOOL):
        self.act = act
        self.tool = tool
        self.ending = ending
        self.calls = 0
        self.tool_results: List[Any] = []

    def create_messages(self, **kwargs):
        return [{"role": "user", "content": kwargs.get("user_prompt", "")}]

    async def _run(self, tool_executor) -> LLMResponse:
        self.calls += 1
        executed = []
        if self.act:
            name, args = self.tool
            result = await tool_executor(name, args)
            self.tool_results.append(result)
            executed.append({"id": "call-1", "name": name, "arguments": args,
                             "result": result})
        if self.ending == "answers":
            response = attach_stop_reason(LLMResponse(content=FALLBACK), "stop")
        elif self.ending == "unfinished":
            response = attach_stop_reason(LLMResponse(content=""), "length")
        else:
            assert self.ending == "no_evidence"
            response = LLMResponse(content="")
        if executed:
            response.executed_tool_calls = executed
        return response

    async def get_response(self, *, tool_executor=None, **kwargs):
        return await self._run(tool_executor)

    async def get_streaming_response_with_tools(self, *, tool_executor=None, **kwargs):
        response = await self._run(tool_executor)
        if response.content:
            yield response.content
        yield response


def _scripted_route(name: str, adapter: Any) -> dict:
    from unittest.mock import AsyncMock

    return {
        "name": name, "vendor": "ollama", "route": name.split(":", 1)[1],
        "client": AsyncMock(), "adapter": adapter, "model": MODEL,
        "is_cloud": False, "is_local": True, "base_url": None,
        "selection_hints": [],
    }


@pytest.fixture
def two_route_service(monkeypatch):
    from unittest.mock import AsyncMock

    from kestrel_sovereign.llm.service import LLMService

    service = LLMService()
    monkeypatch.setattr(service, "_ensure_models_discovered", AsyncMock())
    monkeypatch.setattr(service, "_mandate_preference", {})
    monkeypatch.setattr(service, "config", {
        "route_priority": ["ollama:local", "ollama:spare"],
    })

    def install(first: _InlineToolAdapter) -> _InlineToolAdapter:
        spare = _InlineToolAdapter(act=False, ending="answers")
        monkeypatch.setattr(service, "providers", [
            _scripted_route("ollama:local", first),
            _scripted_route("ollama:spare", spare),
        ])
        return spare

    return service, install


async def _call(service, entry: str, executor) -> Any:
    """``entry`` with ``executor``; its answer, or the text it streamed."""
    messages = [{"role": "user", "content": "send it"}]
    tools = [{"name": INLINE_TOOL[0], "description": "send",
              "parameters": {"type": "object"}}]
    if entry == "generate_with_messages":
        answer = await service.generate_with_messages(
            messages=messages, tools=tools, tool_executor=executor,
        )
        return answer.content
    text = ""
    async for item in service.stream_with_tool_detection(
        messages=messages, tools=tools, tool_executor=executor,
    ):
        if isinstance(item, str):
            text += item
    return text


@pytest.mark.asyncio
@pytest.mark.parametrize('entry', ['generate_with_messages', 'stream_with_tool_detection'])
@pytest.mark.parametrize('codex_callback', [False, True])
async def test_input_suspension_is_original_control_across_adapter_and_service(
        two_route_service, entry, codex_callback):
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.tools.effect_journal import ToolInputSuspended

    service, install = two_route_service
    first = _InlineToolAdapter(act=True, ending='answers')
    spare = install(first)
    signal = ToolInputSuspended(None, [], None)

    async def execute(name, arguments):
        assert (name, arguments) == INLINE_TOOL
        raise signal

    executor = execute
    if codex_callback:
        handler = CodexAdapter()._make_tool_call_handler(execute, 'owned-input-thread',
            frozenset({INLINE_TOOL[0]}))

        async def executor(name, arguments):
            return await handler(dict(threadId='owned-input-thread', callId='owned-input-call',
                tool=name, arguments=arguments))

    with pytest.raises(ToolInputSuspended) as raised:
        await _call(service, entry, executor)
    assert raised.value is signal, 'An original input suspension was converted into provider output'
    assert first.calls == 1 and spare.calls == 0, 'An input suspension triggered another provider'
    assert first.tool_results == [], 'An input suspension was accepted as a successful tool response'


#: Both route walks a turn's answer comes from, x every way the gate rejects
#: a response.
_REJECTED_AFTER_A_TOOL = [
    (entry, ending)
    for entry in ("generate_with_messages", "stream_with_tool_detection")
    for ending in ("unfinished", "no_evidence")
]


@pytest.mark.asyncio
@pytest.mark.parametrize("entry,ending", _REJECTED_AFTER_A_TOOL)
async def test_a_rejected_response_whose_route_ran_a_tool_ends_the_call(
    two_route_service, entry, ending,
):
    """Another route would be asked again and could act again: the call
    fails, with the gate's verdict as its cause, and no fallback runs."""
    from kestrel_sovereign.llm.generation_gate import (
        UnfinishedAfterInlineToolsError,
    )
    from kestrel_sovereign.llm.streaming import LLMStreamingError

    service, install = two_route_service
    first = _InlineToolAdapter(act=True, ending=ending)
    spare = install(first)
    ran = []

    async def executor(name, args):
        ran.append(name)
        return args, {"sent": True}

    with pytest.raises(Exception) as raised:
        await _call(service, entry, executor)

    failure = raised.value
    if entry == "stream_with_tool_detection":
        assert isinstance(failure, LLMStreamingError), failure
        failure = failure.underlying
    assert isinstance(failure, UnfinishedAfterInlineToolsError), failure
    expected = (
        NoCompletionEvidenceError if ending == "no_evidence"
        else OutputCapReachedError
    )
    assert isinstance(failure.__cause__, expected), failure.__cause__
    assert ran == [INLINE_TOOL[0]], "the tool ran once"
    assert spare.calls == 0, "no other route was asked"


@pytest.mark.asyncio
@pytest.mark.parametrize("entry,ending", _REJECTED_AFTER_A_TOOL)
async def test_a_rejected_response_whose_route_ran_no_tool_falls_back(
    two_route_service, entry, ending,
):
    """The same rejection, with no tool run: the other route's answer stands
    alone, and the rejected response contributes nothing."""
    service, install = two_route_service
    first = _InlineToolAdapter(act=False, ending=ending)
    spare = install(first)

    async def executor(name, args):
        raise AssertionError("no tool runs")

    assert await _call(service, entry, executor) == FALLBACK
    assert first.calls == 1 and spare.calls == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("isolated_process_rate_limiter")
@pytest.mark.parametrize("path", ["stream", "invoke"])
async def test_a_turn_whose_route_ran_a_tool_and_did_not_finish_is_not_answered_elsewhere(
    tmp_path, monkeypatch, path,
):
    """A real turn. Its first route runs a real tool through the turn's own
    inline executor and returns a response the gate rejects; a second route
    would answer. The turn fails, records the tool batch's fixed checkpoint
    and no answer, and the second route is never asked."""
    monkeypatch.setattr(oe, "ORCHESTRATOR_TURN_TIMEOUT_SECS", UNREACHED_BOUND)
    async with _booted_agent(tmp_path) as agent:
        unused = _Daemon(lambda body: httpx.Response(
            404, json={"error": f"model '{MODEL}' not found"},
        ))
        answering = _Daemon(lambda body: _complete(FALLBACK, streamed=False))
        first = _route(agent, "local", unused)
        acting = _InlineToolAdapter(
            act=True, ending="unfinished", tool=("state_of_mind", {}),
        )
        # The route's real adapter, with its call replaced by one that runs
        # the turn's tool inline (instance attributes, as a third-party
        # adapter could define them).
        first["adapter"].get_response = acting.get_response
        first["adapter"].get_streaming_response_with_tools = (
            acting.get_streaming_response_with_tools
        )
        service = agent.llm_service
        providers = [first, _route(agent, "spare", answering)]
        monkeypatch.setattr(service, "providers", providers)
        monkeypatch.setattr(service, "config", {
            **(service.config or {}),
            "route_priority": ["ollama:local", "ollama:spare"],
        })
        monkeypatch.setattr(service, "_mandate_preference", {})

        session_id = f"inline-{path}"
        seen = await asyncio.wait_for(
            _run_turn(agent, f"{path}_first", session_id), 30,
        )

        assert acting.calls == 1
        assert len(acting.tool_results) == 1, "the tool ran once"
        assert not answering.chats, "no other route was asked"
        assert not unused.chats
        assert not seen["ok"], seen
        assert FALLBACK not in seen["text"]
        assert await _assistant_rows(agent, session_id) == [
            INCOMPLETE_GENERATION_TOOL_BATCH_CHECKPOINT
        ]
        assert _conversation_holder(agent) is None

# --------------------------------------------------------------------------
# Adapters report the evidence
# --------------------------------------------------------------------------


class _CodexAppServer:
    """The app-server side of one Codex turn that ends with ``status``."""

    def __init__(self, status: Optional[str]) -> None:
        self.status = status

    async def ensure_started(self) -> None:
        return None

    async def request(self, method, params=None, *, timeout=120):
        if method == "config/read":
            return {"config": {}, "origins": {}, "layers": []}
        if method == "model/list":
            return {"data": [{"model": "gpt-5.5", "displayName": "GPT-5.5", "hidden": False}], "nextCursor": None}
        if method == "thread/start":
            return {"thread": {"id": "thr-1"}, "approvalPolicy": "never", "sandbox": {"type": "readOnly", "networkAccess": False}}
        if method == "turn/start":
            return {"turn": {"id": "turn-1"}}
        raise AssertionError(f"unexpected request: {method}")

    def register_server_request_handler(self, method, handler, *, thread_id=None):
        return lambda: None

    def open_turn_sink(self, thread_id):
        return thread_id

    def close_turn_sink(self, thread_id):
        return None

    async def iter_turn_events(self, sink, *, idle_timeout=120, thread_id=None,
                               cancel_token=None):
        turn = {} if self.status is None else {"status": self.status}
        for event in (
            {"method": "item/agentMessage/delta", "params": {"delta": "ok"}},
            {"method": "item/completed",
             "params": {"item": {"type": "agentMessage", "text": "ok"}}},
            {"method": "turn/completed", "params": {"turn": turn}},
        ):
            yield event


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("status,accepted", [
    ("completed", True), ("interrupted", False), (None, False),
])
async def test_a_codex_turn_reports_its_status_as_the_stop_reason(
    streamed, status, accepted,
):
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter

    adapter = CodexAdapter()
    adapter._client = _CodexAppServer(status)
    kwargs = dict(
        client=None, model="gpt-5.5",
        messages=[{"role": "user", "content": "hi"}], session_id=f"s-{streamed}",
    )
    if streamed:
        items = [i async for i in adapter.get_streaming_response_with_tools(**kwargs)]
        response = items[-1]
    else:
        response = await adapter.get_response(**kwargs)

    assert isinstance(response, LLMResponse) and response.content == "ok"
    assert getattr(response, "stop_reason", None) == status
    assert (judge_generation(response) is None) is accepted


def _vertex_candidate(text: str, finish_reason: str):
    from types import SimpleNamespace

    from google.genai import types

    return SimpleNamespace(
        content=SimpleNamespace(parts=[SimpleNamespace(text=text)]),
        finish_reason=types.FinishReason[finish_reason],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason,accepted", [
    ("STOP", True), ("MAX_TOKENS", False), ("SAFETY", False),
])
async def test_vertex_reports_its_finish_reason_as_the_stop_reason(
    finish_reason, accepted,
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from kestrel_sovereign.llm.vertex_adapter import VertexAIAdapter

    candidate = _vertex_candidate("hi", finish_reason)

    async def stream(**_kwargs):
        async def chunks():
            yield SimpleNamespace(text="hi", candidates=None, usage_metadata=None)
            yield SimpleNamespace(text=None, candidates=[candidate], usage_metadata=None)
        return chunks()

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(
        generate_content=AsyncMock(return_value=SimpleNamespace(
            candidates=[candidate], text="hi", usage_metadata=None,
        )),
        generate_content_stream=stream,
    )))
    adapter = VertexAIAdapter()
    messages = [{"role": "user", "content": "hi"}]

    whole = await adapter.get_response(client=client, model="gemini", messages=messages)
    streamed = [
        item async for item in adapter.get_streaming_response_with_tools(
            client=client, model="gemini", messages=messages,
        )
    ][-1]

    for response in (whole, streamed):
        assert getattr(response, "stop_reason", None) == finish_reason
        assert (judge_generation(response) is None) is accepted


class _ProfileAttemptAdapter:
    def __init__(self, attempts, route, replies):
        self.attempts = attempts
        self.route = route
        self.replies = iter(replies)

    async def get_response(self, *, model, messages, tools, **kwargs):
        from copy import deepcopy

        self.attempts.append((self.route, model, deepcopy(messages), deepcopy(tools)))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply() if callable(reply) else reply

    async def get_streaming_response_with_tools(self, **kwargs):
        reply = await self.get_response(**kwargs)
        if reply.content:
            yield reply.content
        yield reply


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", [
    "explicit", "invoke", "cheap-invoke", "same-route", "small-first", "fallback-and-continuation",
    "tracked", "briefing", "overflow", "repair", "switch", "text-only-invoke", "unknown-window",
])
async def test_streamed_prompt_profile_matches_every_outbound_attempt(tmp_path, monkeypatch, scenario):
    from unittest.mock import AsyncMock

    from kestrel_sovereign.agent import token_counter
    from kestrel_sovereign.agent.context_builder import _count_tool_schema_tokens
    from kestrel_sovereign.agent.token_budget import RESPONSE_RESERVE
    from kestrel_sovereign.llm.adapter import ToolCall
    from kestrel_sovereign.llm.constitutional_profile import ConstitutionalProfileService
    from kestrel_sovereign.llm.streaming import LLMStreamingError

    from kestrel_sovereign.agent.context_manager import get_current_injection_tracking

    explicit_override = scenario in {"explicit", "invoke", "cheap-invoke", "same-route", "switch"}
    tracked_evidence = []

    profiles_path = tmp_path / "profiles.toml"
    profiles_path.write_text("""
[profiles.anthropic]
governance_mode = "authoritative"
transparency = "none"
prompt_adaptation = {preamble = "UNLISTED MODEL INSTRUCTIONS"}

[model_overrides.claude-test-primary]
governance_mode = "complementary"
transparency = "published"
prompt_adaptation = {preamble = "PRIMARY MODEL INSTRUCTIONS"}
delegated_principles = {history = "audited"}

[model_overrides.claude-test-fallback]
governance_mode = "reinforcing"
transparency = "opaque"
prompt_adaptation = {preamble = "FALLBACK MODEL INSTRUCTIONS"}
""")
    monkeypatch.setattr(
        "kestrel_sovereign.llm.constitutional_profile._unified_config_path",
        lambda: tmp_path / "unused-unified.toml",
    )
    profiles = ConstitutionalProfileService(profiles_path)
    result = attach_stop_reason(LLMResponse(content=FALLBACK), "stop")
    tool_request = attach_stop_reason(LLMResponse(content="", tool_calls=[
        ToolCall(id="profile-tool", name="state_of_mind", arguments={}),
        ToolCall(id="unregistered", name="not_a_registered_tool", arguments={}),
    ]), "tool_calls")
    attempts = []
    primary_route, fallback_route = "anthropic:api", "anthropic:spare"
    primary, fallback, unlisted = "claude-test-primary", "claude-test-fallback", "claude-test-unlisted"

    async with _booted_agent(tmp_path) as agent:
        service = agent.llm_service
        if scenario == "tracked":
            from kestrel_sdk.features.contributions import ContextClauseRegistration
            from kestrel_sovereign.features.contribution_runtime import (
                ContextClauseRegistry,
                ResolvedContextClause,
            )

            registry = ContextClauseRegistry()
            owner, name = "tests:profiles", "attempt_fixture"
            content = "PRIMARY FEATURE CLAUSE " + "context detail " * 9200
            registration = ContextClauseRegistration(
                owner=owner, name=name, priority=10, renderer=lambda: content,
            )
            registry.register_batch((ResolvedContextClause(owner, name, 10, content, registration),))
            monkeypatch.setattr(agent.context_manager.context_builder, "_context_clause_registry", registry)
        if scenario == "briefing":
            receipt = "full fixture receipt " * 260 + "RECEIPT END"
            monkeypatch.setattr(ConstitutionalProfileService, "format_state_of_mind", lambda *_: receipt)
            monkeypatch.setattr(agent, "_session_briefed", False)
            monkeypatch.setattr(
                agent.context_manager.context_builder, "get_session_briefing",
                lambda: "PRIMARY SESSION BRIEFING " + "briefing detail " * 2600,
            )
        # Force just the synthetic routes and install exact-model profiles
        # through the same service the live context builder reads.
        monkeypatch.setattr(service, "_profile_service", profiles)
        monkeypatch.setattr(service, "_ensure_models_discovered", AsyncMock())
        monkeypatch.setattr(service, "_mandate_preference", (
            {"vendor": "anthropic", "route": "api", "model": primary}
            if explicit_override else {}
        ))
        monkeypatch.setattr(agent, "check_solvency", AsyncMock(return_value=None))
        monkeypatch.setattr(service, "config", {
            **service.config, "route_priority": [primary_route, fallback_route],
        })
        def request_repair():
            monkeypatch.setitem(service._disabled_routes, primary_route, "synthetic route loss")
            return attach_stop_reason(
                LLMResponse(content='<invoke name="state_of_mind">'), "stop",
            )

        def finish_continuation():
            if scenario == "tracked":
                tracked_evidence.append(tuple(list(names) for names in get_current_injection_tracking()))
            elif scenario == "briefing":
                tracked_evidence.append(get_current_injection_tracking())
            return result

        def fail_after_receipt():
            _, _, messages, tools = attempts[-1]
            counter = token_counter.get_token_counter(f"{fallback_route}/{fallback}")
            full = counter.count_messages(messages) + _count_tool_schema_tokens(counter, tools)
            # Both pruning the result and dropping the briefing alone would
            # fit. The live receipt must win that decision.
            monkeypatch.setitem(token_counter._discovered_context_limits,
                                f"{fallback_route}/{fallback}", RESPONSE_RESERVE + full - 300)
            raise RuntimeError("before continuation output")

        if scenario == "briefing":
            primary_replies = [tool_request, fail_after_receipt]
        elif scenario == "same-route":
            primary_replies = [tool_request, result]
        elif explicit_override or scenario == "text-only-invoke":
            primary_replies = [result]
        else:
            primary_replies = [
                RuntimeError("before output"), request_repair if scenario == "repair" else finish_continuation,
            ]

        fallback_replies = [tool_request, result]
        if scenario == "switch":
            fallback_replies = [result]
        elif scenario == "briefing":
            fallback_replies = [finish_continuation]
        monkeypatch.setattr(service, "providers", [
            {**_scripted_route(primary_route, _ProfileAttemptAdapter(
                attempts, primary_route, primary_replies,
            )), "vendor": "anthropic", "model": primary},
            {**_scripted_route(fallback_route, _ProfileAttemptAdapter(
                attempts, fallback_route, fallback_replies,
            )), "vendor": "anthropic", "model": fallback},
        ])
        primary_limit = {"tracked": 256_000, "briefing": 256_000, "small-first": 1_000}
        fallback_limit = {"overflow": 1_000, "small-first": 24_000, "switch": 64_000, "briefing": 16_000}
        for route, model, limit in (
            (primary_route, primary, primary_limit.get(scenario, 64_000)),
            (primary_route, unlisted, 64_000),
            (fallback_route, fallback, fallback_limit.get(scenario, 16_000)),
        ):
            if scenario == "unknown-window" and route == fallback_route:
                continue
            monkeypatch.setitem(token_counter._discovered_context_limits, f"{route}/{model}", limit)
        if scenario == "unknown-window":
            monkeypatch.setattr(token_counter, "DEFAULT_CONTEXT_LIMIT", RESPONSE_RESERVE)
        if scenario == "cheap-invoke":
            monkeypatch.setattr(service, "get_cheap_model", lambda: f"{primary_route}/{unlisted}")
            monkeypatch.setitem(token_counter._discovered_context_limits, f"{primary_route}/cheap", 1_000)
        if scenario == "text-only-invoke":
            from types import SimpleNamespace
            from kestrel_sovereign.llm.model_cache import get_shared_model_cache

            monkeypatch.setattr(get_shared_model_cache(), "get_any", lambda: [
                SimpleNamespace(id=primary, supports_tools=False, size_gb=1),
            ])
            monkeypatch.setattr(agent, "_build_all_tools", lambda: [{
                "type": "function", "function": {
                    "name": "state_of_mind",
                    "description": "Oversized schema " * 50_000,
                    "parameters": {"type": "object", "properties": {}},
                },
            }])
        feature_prompt = (
            "" if scenario == "briefing" else "\n\nOPTIONAL FEATURE LIST\n" + "feature option " * 10500
        )
        monkeypatch.setattr(agent, "_cached_features_prompt", feature_prompt)
        build = AsyncMock(wraps=agent.context_manager.build_context)
        monkeypatch.setattr(agent.context_manager, "build_context", build)
        commit = AsyncMock(wraps=agent.context_manager._commit_and_render_plan)
        monkeypatch.setattr(agent.context_manager, "_commit_and_render_plan", commit)
        write = AsyncMock(wraps=agent.privacy_agent.add_conversation)
        monkeypatch.setattr(agent.privacy_agent, "add_conversation", write)

        monkeypatch.setattr(
            "kestrel_sovereign.agent.preturn_state.prepare_turn_state_addendum",
            AsyncMock(return_value="PRESERVE THIS FRAMEWORK ADDENDUM"),
        )
        async def run_turn(selector=None):
            if scenario in {"invoke", "cheap-invoke", "text-only-invoke"}:
                response = await agent.process_input(
                    "Check the runtime instructions.",
                    model_override={"cheap-invoke": "cheap", "text-only-invoke": None}.get(
                        scenario, f"{primary_route}/{unlisted}",
                    ),
                    session_id="attempt-profiles",
                )
                return [response]
            return [
                chunk async for chunk in agent.process_input_streaming(
                    "Check the runtime instructions.",
                    model_override=selector or (f"{primary_route}/{unlisted}" if explicit_override else None),
                    session_id="attempt-profiles",
                )
            ]

        if scenario == "overflow":
            with pytest.raises(LLMStreamingError, match="exceeds its payload budget"):
                await run_turn()
            assert [(route, model) for route, model, _, _ in attempts] == [(primary_route, primary)]
            assert build.await_count == 1
            assert not any(
                call.kwargs.get("metadata", {}).get("operator_signal")
                for call in write.await_args_list
            )
            return

        if scenario == "switch":
            from kestrel_sovereign.agent.operator_signals import (
                SOURCE_AUTO_MODE,
                SOURCE_GOVERNANCE_DELTA,
                _fallback_user_notice,
                _format_governance_notice,
            )

            stale = _fallback_user_notice(
                "A saved operator note.\n\n" + _format_governance_notice({"model": "stale-model"}),
            )
            await agent.privacy_agent.add_conversation(
                "user", stale, session_id="attempt-profiles", rendered_content=stale,
                metadata={
                    "sent_form": True, "operator_signal": True,
                    "operator_signal_sources": [SOURCE_AUTO_MODE, SOURCE_GOVERNANCE_DELTA],
                },
            )
            write.reset_mock()
            agent.operator_signal_producer.enqueue_auto_mode("session")
        chunks = await run_turn()
        assert FALLBACK in "".join(chunk for chunk in chunks if isinstance(chunk, str))
        if scenario == "unknown-window":
            assert token_counter.get_token_counter(f"{fallback_route}/{fallback}").resolved_context_limit() is None
            fallback_messages, = [messages for route, _, messages, _ in attempts if route == fallback_route]
            assert "--- GOVERNING CONSTITUTION ---" in fallback_messages[0]["content"]
            assert "Check the runtime instructions." in json.dumps(fallback_messages)
            return
        assert build.await_count == commit.await_count == 1
        assert sum(
            call.args[0] == "user" and not call.kwargs.get("metadata", {}).get("operator_signal")
            for call in write.await_args_list
        ) == 1
        if scenario == "cheap-invoke":
            assert commit.await_args.args[0].model == f"{primary_route}/{unlisted}"
        if scenario == "switch":
            # Start with a user-role notice, then pin a different profile in the same session.
            second = await run_turn(f"{fallback_route}/{fallback}")
            assert FALLBACK in "".join(chunk for chunk in second if isinstance(chunk, str))
            notices = [call for call in write.await_args_list
                       if (call.kwargs.get("metadata") or {}).get("operator_signal")]
            assert any("operator.auto_mode" in call.kwargs["metadata"]["operator_signal_sources"]
                       for call in notices)
            assert all("operator.governance_delta" not in call.kwargs["metadata"]["operator_signal_sources"]
                       for call in notices)
        expected_attempts = [(primary_route, unlisted)] if explicit_override else [
            (primary_route, primary), (fallback_route, fallback), (primary_route, primary),
        ]
        if scenario == "switch":
            expected_attempts += [(fallback_route, fallback)]
        if scenario == "text-only-invoke":
            expected_attempts = [(primary_route, primary)]
            assert commit.await_args.args[0].budget_summary["external_reserved_tokens"] == 0
            assert all(not tools for _, _, _, tools in attempts)
        if scenario == "same-route":
            expected_attempts *= 2
        if scenario == "small-first":
            expected_attempts = [(fallback_route, fallback)] * 2
        if scenario == "briefing":
            expected_attempts = [(primary_route, primary)] * 2 + [(fallback_route, fallback)]
        if scenario == "repair":
            expected_attempts.append((fallback_route, fallback))
        assert [(route, model) for route, model, _, _ in attempts] == expected_attempts

        expected = {
            primary: ("PRIMARY MODEL INSTRUCTIONS", "COMPLEMENTARY"),
            fallback: ("FALLBACK MODEL INSTRUCTIONS", "REINFORCING"),
            unlisted: ("UNLISTED MODEL INSTRUCTIONS", "AUTHORITATIVE"),
        }
        for route, model, messages, tools in attempts:
            preamble, governance = expected[model]
            system = messages[0]["content"]
            if scenario == "small-first":
                planned = commit.await_args.args[0].assembly.system_prompt
                assert (preamble in system) == (preamble in planned)
            else:
                assert preamble in system
            assert all(other not in system for other, _ in expected.values() if other != preamble)
            assert "PRESERVE THIS FRAMEWORK ADDENDUM" in system
            assert "--- GOVERNING CONSTITUTION ---" in system
            if scenario in {"tracked", "briefing"}:
                optional = {
                    "tracked": "PRIMARY FEATURE CLAUSE",
                    "briefing": "PRIMARY SESSION BRIEFING",
                }[scenario]
                assert (optional in system) == (model != fallback)
            outbound = "\n".join(message.get("content", "") for message in messages)
            if scenario == "switch":
                assert "A saved operator note." in outbound
                assert "stale-model" not in outbound
            notices = [message["content"] for message in messages
                       if "constitutional governance state has changed" in message.get("content", "")]
            assert len(notices) == 1
            assert f"Current model route: {route} / {model}." in notices[0]
            assert f"Governance mode: {governance}." in notices[0]
            if scenario not in {"tracked", "briefing"}:
                assert ("OPTIONAL FEATURE LIST" in outbound) == (model != fallback or scenario == "switch")
            counter = token_counter.get_token_counter(f"{route}/{model}")
            remaining = counter.get_context_limit() - RESPONSE_RESERVE - (
                counter.count_messages(messages) + _count_tool_schema_tokens(counter, tools)
            )
            assert remaining >= 0
            if scenario == "tracked" and model == fallback:
                assert remaining > 2048
                assert "remaining token budget" not in outbound
            if scenario != "switch":
                assert tools == attempts[0][3]

        if scenario == "same-route":
            assert attempts[-1][2][-1]["role"] == "tool"

        if scenario in {"tracked", "briefing"}:
            (injected, dropped), = tracked_evidence
            clause = "attempt_fixture" if scenario == "tracked" else "briefing"
            assert not any(clause in name.lower() for name in injected)
            assert any(clause in name.lower() for name in dropped)
        if not explicit_override and scenario not in {"small-first", "text-only-invoke"}:
            # Only the admitted batch ran. The rejected first attempt wrote no
            # operator message and the unknown tool did not gain a binding.
            continuation = attempts[2][2]
            results = {m["tool_call_id"]: m["content"] for m in continuation if m["role"] == "tool"}
            assert set(results) == {"profile-tool", "unregistered"}
            assert "not_a_registered_tool" in results["unregistered"]
            if scenario == "briefing":
                assert "RECEIPT END" in results["profile-tool"]
            assert not any(
                "operator.governance_delta" in (call.kwargs.get("metadata") or {}).get("operator_signal_sources", ())
                for call in write.await_args_list
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("cold_auto", [False, True])
async def test_unknown_primary_window_accepts_required_tool_schemas(tmp_path, monkeypatch, streaming, cold_auto):
    from unittest.mock import AsyncMock

    from kestrel_sovereign.agent.context_builder import _count_tool_schema_tokens
    from kestrel_sovereign.agent.token_counter import DEFAULT_CONTEXT_LIMIT, _discovered_context_limits, get_token_counter

    attempts = []
    route_name = "ollama:local"
    model = "uncatalogued-workstation-model"
    counter = get_token_counter(f"{route_name}/{model}")
    assert counter.resolved_context_limit() is None
    tools = [{"type": "function", "function": {
        "name": "state_of_mind", "description": "Required tool schema. " * 10_000,
        "parameters": {"type": "object", "properties": {}},
    }}]
    assert _count_tool_schema_tokens(counter, tools) > DEFAULT_CONTEXT_LIMIT
    adapter = _ProfileAttemptAdapter(attempts, route_name, [attach_stop_reason(LLMResponse(content=FALLBACK), "stop")])
    route = {**_scripted_route(route_name, adapter), "model": "auto" if cold_auto else model}
    async with _booted_agent(tmp_path) as agent:
        service = agent.llm_service
        _install_attempt_profiles(service, monkeypatch, tmp_path)
        monkeypatch.setattr(agent, "_build_all_tools", lambda: tools)
        monkeypatch.setattr(agent, "check_solvency", AsyncMock(return_value=None))
        providers = [route]
        if cold_auto:
            fallback_name, fallback_model = "ollama:spare", "limited-workstation-model"
            fallback = _ProfileAttemptAdapter(attempts, fallback_name, [RuntimeError("fallback must not be asked")])
            providers.append({**_scripted_route(fallback_name, fallback), "model": fallback_model})
            monkeypatch.setitem(_discovered_context_limits, f"{fallback_name}/{fallback_model}", 4_000)

            async def discover(**kwargs):
                route["model"] = model
                monkeypatch.setitem(_discovered_context_limits, f"{route_name}/{model}", 128_000)

            monkeypatch.setattr(service, "_ensure_models_discovered", discover)
        monkeypatch.setattr(service, "providers", providers)
        monkeypatch.setattr(service, "config", {**service.config, "route_priority": [p["name"] for p in providers]})
        await agent.privacy_agent.add_conversation(
            "user", "Preserve this earlier message when the model window is provisional.", session_id="unknown-window",
        )
        outcome = await _run_turn(agent, "stream" if streaming else "invoke", "unknown-window")

    assert outcome["ok"] and FALLBACK in outcome["text"], outcome
    (_, wire_model, messages, wire_tools), = attempts
    assert wire_model == model
    assert "--- GOVERNING CONSTITUTION ---" in messages[0]["content"]
    assert "Preserve this earlier message" in json.dumps(messages)
    assert "remaining token budget" not in json.dumps(messages)
    assert _count_tool_schema_tokens(counter, wire_tools) > DEFAULT_CONTEXT_LIMIT


def _install_attempt_profiles(service, monkeypatch, tmp_path):
    from unittest.mock import AsyncMock

    from kestrel_sovereign.llm.constitutional_profile import ConstitutionalProfileService

    path = tmp_path / "wire-profiles.toml"
    path.write_text("""
[model_overrides.claude-test-wire]
governance_mode = "reinforcing"
transparency = "opaque"
prompt_adaptation = {preamble = "ANTHROPIC WIRE PROFILE"}

[model_overrides.claude-opus-5]
governance_mode = "reinforcing"
transparency = "opaque"
prompt_adaptation = {preamble = "ANTHROPIC WIRE PROFILE"}

[model_overrides.claude-plan-opus-resolved]
governance_mode = "complementary"
transparency = "published"
prompt_adaptation = {preamble = "CLAUDE PLAN ALIAS PROFILE"}

[model_overrides."gpt-5.4"]
governance_mode = "authoritative"
transparency = "none"
prompt_adaptation = {preamble = "CHANGED CODEX DEFAULT PROFILE"}

[model_overrides."gpt-5.5"]
governance_mode = "complementary"
transparency = "published"
prompt_adaptation = {preamble = "CODEX WIRE PROFILE"}
""")
    monkeypatch.setattr(
        "kestrel_sovereign.llm.constitutional_profile._unified_config_path",
        lambda: tmp_path / "unused-unified.toml",
    )
    monkeypatch.setattr(service, "_profile_service", ConstitutionalProfileService(path))
    monkeypatch.setattr(service, "_ensure_models_discovered", AsyncMock())
    monkeypatch.setattr(service, "_mandate_preference", {})


@pytest.mark.asyncio
@pytest.mark.parametrize("next_request", ["none", "continuation", "repair", "legacy-repair"])
async def test_prefixed_anthropic_override_renders_for_every_wire_request(tmp_path, monkeypatch, next_request):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from kestrel_sovereign.llm.anthropic_adapter import AnthropicAdapter
    from tests.unit.test_anthropic_output_ceiling import _Stream, _ev, _text_events, _text
    from tests.utils.anthropic_client import models_api

    end_events = _text_events(FALLBACK, stop_reason="end_turn")
    messages_api = SimpleNamespace(stream=Mock())
    if next_request == "none":
        messages_api.stream.return_value = _Stream(end_events)
    else:
        tool_events = [
            _ev("content_block_start", index=0, content_block=SimpleNamespace(
                type="tool_use", id="profile-tool", name="state_of_mind", input={},
            )),
            _ev("content_block_stop", index=0),
            _ev("message_delta", delta=SimpleNamespace(stop_reason="tool_use")),
            _ev("message_stop"),
        ]
        messages_api.stream.side_effect = [_Stream(tool_events), _Stream(end_events)]
        if next_request in {"repair", "legacy-repair"}:
            repair = _Stream([])
            repair.get_final_message = AsyncMock(return_value=SimpleNamespace(
                content=[_text(FALLBACK)], stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=5, output_tokens=5),
            ))
            messages_api.stream.side_effect = [
                _Stream(tool_events),
                _Stream(_text_events('<invoke name="state_of_mind">', stop_reason="end_turn")),
                repair,
            ]
    client = SimpleNamespace(messages=messages_api, models=models_api())
    adapter = AnthropicAdapter()
    route = {
        **_scripted_route("anthropic:api", adapter),
        "vendor": "anthropic", "model": "anthropic/claude-opus-5", "client": client,
        "capabilities": adapter.provider_capabilities().to_dict(),
    }
    async with _booted_agent(tmp_path) as agent:
        service = agent.llm_service
        _install_attempt_profiles(service, monkeypatch, tmp_path)
        monkeypatch.setattr(agent, "check_solvency", AsyncMock(return_value=None))
        monkeypatch.setattr(service, "providers", [route])
        monkeypatch.setattr(service, "config", {**service.config, "route_priority": [route["name"]]})
        repair_messages = []
        if next_request == "legacy-repair":
            dispatch = service.generate_with_messages

            async def legacy_generate(**kwargs):
                assert "prepare_attempt" not in kwargs
                repair_messages.append(kwargs["messages"])
                return await dispatch(**kwargs)

            monkeypatch.setattr(service, "generate_with_messages", legacy_generate)
        chunks = [chunk async for chunk in agent.process_input_streaming(
            "Check the native Anthropic request.",
            model_override="anthropic:api/anthropic/claude-opus-5",
            session_id="prefixed-anthropic",
        )]
        assert FALLBACK in "".join(chunk for chunk in chunks if isinstance(chunk, str))
        requests = messages_api.stream.call_args_list
        assert len(requests) == {"none": 1, "continuation": 2, "repair": 3, "legacy-repair": 3}[next_request]
        if next_request == "legacy-repair":
            (repair_payload,) = repair_messages
            assert "--- GOVERNING CONSTITUTION ---" in repair_payload[0]["content"]
            assert any(message.get("tool_call_id") == "profile-tool" for message in repair_payload)
            return
        for call in requests:
            wire = call.kwargs
            assert wire["model"] == "claude-opus-5"
            assert "ANTHROPIC WIRE PROFILE" in json.dumps(wire["system"])
            assert "Governance mode: REINFORCING" in json.dumps(
                [wire["messages"], wire["system"]],
            )


class _PromptProfileCodexServer(_CodexAppServer):
    def __init__(self):
        super().__init__("completed")
        self.requests = []

    async def request(self, method, params=None, *, timeout=120):
        self.requests.append((method, params))
        if method == "config/read":
            return {"config": {"model": "gpt-5.5"}, "origins": {}, "layers": []}
        return await super().request(method, params, timeout=timeout)

    async def aclose(self):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("repair", [False, True], ids=["stream", "repair"])
async def test_cold_codex_fallback_budgets_the_native_prompt(tmp_path, monkeypatch, repair):
    from unittest.mock import AsyncMock

    from kestrel_sovereign.agent import token_counter
    from kestrel_sovereign.agent.context_builder import _count_tool_schema_tokens
    from kestrel_sovereign.agent.streaming import TurnPrompt
    from kestrel_sovereign.agent.token_budget import RESPONSE_RESERVE
    from kestrel_sovereign.llm.adapter import ToolCall
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.llm.service import LLMServiceError
    from kestrel_sovereign.llm.streaming import LLMStreamingError

    route = "openai:plan"
    budget_model = f"{route}/gpt-5.5"
    raw_counts = []
    prepare = TurnPrompt.prepare

    async def capture_core_prompt(self, attempt, provider, messages, tools, **kwargs):
        prepared = await prepare(self, attempt, provider, messages, tools, **kwargs)
        if attempt.route == route:
            counter = token_counter.get_token_counter(attempt.budget_model)
            raw_counts.append((
                counter.count_messages(prepared.messages) + _count_tool_schema_tokens(counter, tools),
                counter.count(prepared.system_prompt),
            ))
        return prepared

    monkeypatch.setattr(TurnPrompt, "prepare", capture_core_prompt)
    async with _booted_agent(tmp_path) as agent:
        service = agent.llm_service
        _install_attempt_profiles(service, monkeypatch, tmp_path)
        monkeypatch.setattr(agent, "check_solvency", AsyncMock(return_value=None))
        monkeypatch.setattr(agent, "_cached_features_prompt", "")
        monkeypatch.setattr(
            "kestrel_sovereign.agent.preturn_state.prepare_turn_state_addendum",
            AsyncMock(return_value="REQUIRED TURN STATE"),
        )
        primary = "ollama:local"
        monkeypatch.setattr(service, "config", {**service.config, "route_priority": [primary, route]})

        def request_repair():
            monkeypatch.setitem(service._disabled_routes, primary, "primary unavailable for repair")
            return attach_stop_reason(LLMResponse(content='<invoke name="state_of_mind">'), "stop")

        def configure_routes():
            service._disabled_routes.pop(primary, None)
            replies = [RuntimeError("before output")]
            if repair:
                replies = [
                    attach_stop_reason(LLMResponse(content="", tool_calls=[
                        ToolCall(id="state", name="not_a_registered_tool", arguments={}),
                    ]), "tool_calls"),
                    request_repair,
                ]
            codex = CodexAdapter()
            server = _PromptProfileCodexServer()
            codex._client = server
            monkeypatch.setattr(service, "providers", [
                _scripted_route(primary, _ProfileAttemptAdapter([], primary, replies)),
                {**_scripted_route(route, codex), "vendor": "openai", "model": "auto",
                 "capabilities": codex.provider_capabilities().to_dict()},
            ])
            assert codex.current_auto_model() is None
            return server

        async def run_turn(session):
            return [chunk async for chunk in agent.process_input_streaming(
                "Check the native Codex request.", session_id=session,
            )]

        monkeypatch.setitem(token_counter._discovered_context_limits, budget_model, 64_000)
        server = configure_routes()
        assert "ok" in "".join(chunk for chunk in await run_turn("codex-fits") if isinstance(chunk, str))
        thread, = [params for method, params in server.requests if method == "thread/start"]
        turn, = [params for method, params in server.requests if method == "turn/start"]
        assert thread["model"] == "gpt-5.5"
        assert "CODEX WIRE PROFILE" in thread["developerInstructions"]
        assert "REQUIRED TURN STATE" in thread["developerInstructions"]
        assert "Governance mode: COMPLEMENTARY" in json.dumps(turn)
        core_tokens, core_system_tokens = raw_counts.pop()
        counter = token_counter.get_token_counter(budget_model)
        native_extra = counter.count(thread["developerInstructions"]) - core_system_tokens
        assert native_extra > 200
        monkeypatch.setitem(
            token_counter._discovered_context_limits, budget_model,
            RESPONSE_RESERVE + core_tokens + native_extra // 4,
        )
        server = configure_routes()
        error = LLMServiceError if repair else LLMStreamingError
        with pytest.raises(error, match="exceeds its payload budget"):
            await run_turn("codex-overflow")
        assert any(method == "model/list" for method, _ in server.requests)
        assert all(method not in {"thread/start", "turn/start"} for method, _ in server.requests)
        assert raw_counts == []


def _large_test_png():
    from io import BytesIO
    from random import Random

    from PIL import Image

    image = Image.frombytes("RGB", (512, 512), Random(4544).randbytes(512 * 512 * 3))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize("route_name", ["ollama:local", "vertex_ai:cloud"])
async def test_streamed_image_budget_preserves_native_payload(tmp_path, monkeypatch, route_name):
    from base64 import b64decode
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from kestrel_sovereign.agent import token_counter
    from kestrel_sovereign.llm.image_utils import IMAGE_CONTEXT_RESERVE, project_image_budget
    from kestrel_sovereign.llm.vertex_adapter import VertexAIAdapter

    prompt = "Describe the attached image."
    image = _large_test_png()
    async with _booted_agent(tmp_path) as agent:
        service = agent.llm_service
        _install_attempt_profiles(service, monkeypatch, tmp_path)
        if route_name == "ollama:local":
            daemon = _Daemon(lambda body: _complete(FALLBACK, streamed=body.get("stream", True)))
            route = _route(agent, "local", daemon)
        else:
            candidate = _vertex_candidate(FALLBACK, "STOP")
            response = SimpleNamespace(candidates=[candidate], text=FALLBACK, usage_metadata=None)
            generate = AsyncMock(return_value=response)

            async def stream(**kwargs):
                async def chunks():
                    yield await generate(**kwargs)
                return chunks()

            adapter = VertexAIAdapter(project_id="synthetic-project")
            client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=generate, generate_content_stream=stream,
            )))
            route = {**_scripted_route(route_name, adapter), "vendor": "vertex_ai",
                     "model": "gemini-2.5-pro", "client": client,
                     "capabilities": adapter.provider_capabilities().to_dict()}
        monkeypatch.setattr(agent, "check_solvency", AsyncMock(return_value=None))
        monkeypatch.setattr(agent, "_resolve_eager_images", AsyncMock(return_value=[image]))
        monkeypatch.setattr(service, "_discovered_model_supports_vision", lambda *_: True)
        monkeypatch.setattr(service, "providers", [route])
        monkeypatch.setattr(service, "config", {**service.config, "route_priority": [route_name]})
        monkeypatch.setitem(token_counter._discovered_context_limits, f"{route_name}/{route['model']}", 200_000)
        chunks = [chunk async for chunk in agent.process_input_streaming(
            prompt, session_id="native-image-budget", attachments=[{"id": "fixture"}],
        )]
        assert FALLBACK in "".join(chunk for chunk in chunks if isinstance(chunk, str))

        if route_name == "ollama:local":
            chat, = daemon.chats
            human, = [message for message in chat["messages"] if message.get("images")]
            assert prompt in human["content"]
            encoded, = human["images"]
        else:
            generate.assert_awaited_once()
            human, = [content for content in generate.call_args.kwargs["contents"]
                      if any("inline_data" in part for part in content["parts"])]
            assert any(prompt in part.get("text", "") for part in human["parts"])
            encoded, = [part["inline_data"]["data"] for part in human["parts"] if "inline_data" in part]
        assert b64decode(encoded) == image
        native = route["adapter"].create_messages(user_prompt=prompt, images=[image])
        projected, reserve = project_image_budget(native)
        assert reserve == IMAGE_CONTEXT_RESERVE
        assert prompt in json.dumps(projected)
        assert len(json.dumps(projected)) < 256


@pytest.mark.asyncio
@pytest.mark.parametrize(("fallback", "scenario", "inline_notice"), [
    (route, scenario, route == "openai:plan")
    for route in ("openai:api", "openai:plan") for scenario in ("stream", "overflow", "overflow-control", "repair")
] + [
    ("openai:plan", "stream", False),
    ("openai:plan", "repair", False),
    ("openai:plan", "late-overflow", True),
    ("openai:plan", "restart", True),
])
async def test_continuation_keeps_eager_images_on_the_human_request(
    tmp_path, monkeypatch, scenario, fallback, inline_notice,
):
    from unittest.mock import AsyncMock

    from openai import AsyncOpenAI

    from kestrel_sovereign.llm.adapter import ToolCall
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.llm.codex_app_server import CodexAppServerRuntimeChanged
    from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter

    codex = fallback == "openai:plan"
    model = "gpt-5.5" if codex else "gpt-4o"
    sent = []

    class ImageCodexServer(_PromptProfileCodexServer):
        restart_pending = False
        restart_count = 0

        async def request(self, method, params=None, *, timeout=120):
            if method == "model/list":
                if self.restart_pending:
                    self.restart_pending = False
                    self.restart_count += 1
                    raise CodexAppServerRuntimeChanged("Codex restarted during its first vision catalog read")
                return {"data": [{
                    "model": model, "hidden": False, "inputModalities": ["text", "image"],
                }], "nextCursor": None}
            result = await super().request(method, params, timeout=timeout)
            if method == "thread/start" and scenario == "late-overflow":
                result["modelContextWindow"] = 4096
            return result

    server = ImageCodexServer()

    def reply(request):
        sent.append(json.loads(request.content))
        if not sent[-1].get("stream"):
            return httpx.Response(200, json={
                "id": "chatcmpl-profile", "object": "chat.completion",
                "created": 0, "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": FALLBACK},
                             "finish_reason": "stop"}],
            })
        event = {
            "id": "chatcmpl-profile", "object": "chat.completion.chunk",
            "created": 0, "model": "gpt-4o",
            "choices": [{"index": 0, "delta": {"content": FALLBACK}, "finish_reason": "stop"}],
        }
        return httpx.Response(200, content=b"data: " + _line(event) + b"\ndata: [DONE]\n\n")

    async with AsyncOpenAI(
        api_key="synthetic", base_url="https://openai.test/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
    ) as client, _booted_agent(tmp_path) as agent:
        service = agent.llm_service
        _install_attempt_profiles(service, monkeypatch, tmp_path)
        monkeypatch.setattr(agent, "check_solvency", AsyncMock(return_value=None))
        from kestrel_sovereign.agent import token_counter
        from kestrel_sovereign.llm.model_catalog import get_catalog_service
        from kestrel_sovereign.llm.streaming import LLMStreamingError

        image = _large_test_png()
        attachments = [] if scenario == "overflow-control" else [image]
        monkeypatch.setattr(agent, "_resolve_eager_images", AsyncMock(return_value=attachments))
        monkeypatch.setattr(service, "_discovered_model_supports_vision", lambda route, _: route == "openai:api")
        budget_model = f"{fallback}/{model}"
        monkeypatch.setitem(token_counter._discovered_context_limits, budget_model, 200_000)
        if scenario == "late-overflow":
            catalog = get_catalog_service()
            monkeypatch.setattr(catalog, "_discovered_route_context_caps", {})
        if scenario in ("overflow", "overflow-control"):
            from kestrel_sovereign.agent.token_budget import RESPONSE_RESERVE
            from kestrel_sovereign.llm.image_utils import IMAGE_CONTEXT_RESERVE

            monkeypatch.setitem(token_counter._discovered_context_limits, budget_model,
                                RESPONSE_RESERVE + IMAGE_CONTEXT_RESERVE + 5000)
        primary = "anthropic:api"

        def tool_request():
            if scenario != "repair":
                monkeypatch.setitem(service._disabled_routes, primary, "primary unavailable for continuation")
            if scenario == "restart":
                server.restart_pending = True
            return attach_stop_reason(LLMResponse(content="", tool_calls=[
                ToolCall(id="check", name="state_of_mind", arguments={}),
            ]), "tool_calls")

        def request_repair():
            monkeypatch.setitem(service._disabled_routes, primary, "primary unavailable for repair")
            return attach_stop_reason(LLMResponse(content='<invoke name="state_of_mind">'), "stop")

        if codex:
            adapter = CodexAdapter()
            adapter._client = server
            if not inline_notice:
                monkeypatch.setattr(adapter, "_model_supports_inline_system", lambda model: False)
            capabilities = adapter.provider_capabilities().to_dict()
        else:
            adapter = OpenAIAdapter()
            capabilities = {"supports_inline_system": False}
        monkeypatch.setattr(service, "config", {**service.config, "route_priority": [primary, fallback]})
        monkeypatch.setattr(service, "providers", [
            {**_scripted_route(primary, _ProfileAttemptAdapter([], primary, [tool_request, request_repair])),
             "vendor": "anthropic", "model": "claude-test-wire"},
            {**_scripted_route(fallback, adapter), "vendor": "openai",
             "model": model, "client": client, "capabilities": capabilities},
        ])
        async def run_turn():
            return [chunk async for chunk in agent.process_input_streaming(
                "Check the attached image.", attachments=[{"id": "fixture"}], session_id="image-continuation",
            )]

        if scenario in ("overflow", "late-overflow"):
            with pytest.raises(LLMStreamingError, match="exceeds its payload budget"):
                await run_turn()
            assert not sent
            assert not any(method == "turn/start" for method, _ in server.requests)
            assert any(method == "thread/start" for method, _ in server.requests) == (scenario == "late-overflow")
            return
        output = "".join(chunk for chunk in await run_turn() if isinstance(chunk, str))
        if scenario == "overflow-control":
            if codex:
                assert "ok" in output
                assert any(method == "turn/start" for method, _ in server.requests)
            else:
                assert FALLBACK in output and len(sent) == 1
            return
        if codex:
            assert "ok" in output
            turn, = (params for method, params in server.requests if method == "turn/start")
            assert [part["type"] for part in turn["input"]].count("localImage") == 1
            assert "Check the attached image." in json.dumps(turn["input"])
            assert "Completed continuation history" in json.dumps(turn["input"])
            assert '"tool_call_id": "check"' in turn["input"][-1]["text"]
            if scenario == "repair":
                assert oe.TOOL_CALL_AS_TEXT_REPAIR_PROMPT in turn["input"][-1]["text"]
            if inline_notice:
                assert "Governance mode: COMPLEMENTARY" in turn["collaborationMode"]["settings"]["developer_instructions"]
            else:
                assert "Governance mode: COMPLEMENTARY" in json.dumps(turn["input"])
            assert server.restart_count == (1 if scenario == "restart" else 0)
            return
        assert FALLBACK in output
        request, = sent
        human, notice, *correction = [
            message["content"] for message in request["messages"] if message["role"] == "user"
        ]
        assert correction == ([oe.TOOL_CALL_AS_TEXT_REPAIR_PROMPT] if scenario == "repair" else [])
        assert any(message.get("tool_call_id") == "check" for message in request["messages"])
        assert isinstance(human, list)
        assert [part["type"] for part in human].count("image_url") == 1
        assert "Check the attached image." in json.dumps(human)
        assert isinstance(notice, str) and "constitutional governance state has changed" in notice


@pytest.mark.asyncio
@pytest.mark.parametrize("config_outcome", [
    "healthy", "stall", "runtime-changed", "thread-start", "unidentified", "default-rejected",
])
@pytest.mark.parametrize("streaming", [False, True])
async def test_codex_attempt_config_uses_transport_deadline(tmp_path, monkeypatch, config_outcome, streaming):
    from unittest.mock import AsyncMock

    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.llm.codex_app_server import (
        CodexAppServerError, CodexAppServerRuntimeChanged, CodexAppServerTransportError,
    )
    from kestrel_sovereign.agent import token_counter
    from kestrel_sovereign.llm.streaming import LLMStreamingError

    class Server(_PromptProfileCodexServer):
        config_reads = 0
        closed_probes = 0
        unmarked = config_outcome in ("thread-start", "unidentified", "default-rejected")

        def close_turn_sink(self, thread_id):
            if thread_id == "model-probe":
                self.closed_probes += 1
            return super().close_turn_sink(thread_id)

        async def request(self, method, params=None, *, timeout=120):
            if method == "config/read":
                self.config_reads += 1
                assert timeout == 30
                await asyncio.sleep(0.080)
                if config_outcome == "stall":
                    raise CodexAppServerTransportError("config/read timed out")
                if config_outcome == "runtime-changed" and self.config_reads >= 2:
                    if self.config_reads == 2:
                        raise CodexAppServerRuntimeChanged("Codex process changed during config/read")
                    return {"config": {"model": "gpt-5.4"}, "origins": {}, "layers": []}
                if self.unmarked:
                    self.requests.append((method, params))
                    return {"config": {}, "origins": {}, "layers": []}
            if method == "model/list" and (self.unmarked or config_outcome == "runtime-changed"):
                return {"data": [{"model": model, "hidden": False}
                                 for model in ("gpt-5.5", "gpt-5.4")], "nextCursor": None}
            if method == "thread/start" and params.get("ephemeral"):
                self.requests.append((method, params))
                assert "model" not in params and "developerInstructions" not in params
                assert "dynamicTools" not in params and params["persistExtendedHistory"] is False
                if config_outcome == "default-rejected":
                    raise CodexAppServerError("thread/start rejected before any submission")
                return {
                    "thread": {"id": "model-probe"},
                    "model": "gpt-5.5" if config_outcome == "thread-start" else None,
                    "approvalPolicy": "never", "sandbox": {"type": "readOnly", "networkAccess": False},
                }
            if method == "thread/unsubscribe":
                self.requests.append((method, params))
                assert params == {"threadId": "model-probe"}
                return {"status": "unsubscribed"}
            return await super().request(method, params, timeout=timeout)

    adapter = CodexAdapter()
    server = adapter._client = Server()
    paid_attempts = []
    auto = {**_scripted_route("openai:plan", adapter), "vendor": "openai",
            "model": "auto", "capabilities": adapter.provider_capabilities().to_dict()}
    paid = {**_scripted_route("openai:api", _ProfileAttemptAdapter(
        paid_attempts, "openai:api", [attach_stop_reason(LLMResponse(content=FALLBACK), "stop")],
    )), "vendor": "openai", "model": "gpt-4o", "is_local": False, "is_cloud": True}
    async with _booted_agent(tmp_path) as agent:
        service = agent.llm_service
        _install_attempt_profiles(service, monkeypatch, tmp_path)
        monkeypatch.setattr(agent, "check_solvency", AsyncMock(return_value=None))
        monkeypatch.setattr(service, "providers", [auto, paid])
        monkeypatch.setattr(service, "config", {
            **service.config, "route_priority": [auto["name"], paid["name"]],
            "discovery_route_deadline_seconds": 0.025, "allow_paid_fallback": True,
        })

        monkeypatch.setitem(token_counter._discovered_context_limits, "openai:plan/gpt-5.5", 64_000)
        outcome = await _run_turn(agent, "stream" if streaming else "invoke", "codex-deadline")
        if config_outcome == "default-rejected":
            assert outcome["ok"] and FALLBACK in outcome["text"], outcome
            assert len(paid_attempts) == 1
            assert not any(method == "turn/start" for method, _ in server.requests)
            return
        if config_outcome in ("stall", "unidentified"):
            assert not outcome["ok"]
            if streaming:
                assert isinstance(outcome["error"], LLMStreamingError)
                assert "Harness-owned route openai:plan failed" in str(outcome["error"])
            assert not any(method == "turn/start" for method, _ in server.requests)
        else:
            assert outcome["ok"] and "ok" in outcome["text"], outcome
            thread, = [params for method, params in server.requests
                       if method == "thread/start" and not params.get("ephemeral")]
            if config_outcome == "runtime-changed":
                assert server.config_reads == 3  # planning, refused attempt, recovered attempt
                assert thread["model"] == "gpt-5.4"
                assert "CHANGED CODEX DEFAULT PROFILE" in thread["developerInstructions"]
            else:
                assert server.config_reads == 2  # scoped planning and the serving attempt
                assert thread["model"] == "gpt-5.5"
                assert "CODEX WIRE PROFILE" in thread["developerInstructions"]
            turn, = [params for method, params in server.requests if method == "turn/start"]
            assert turn["threadId"] != "model-probe"
        assert paid_attempts == []
        probes = sum(method == "thread/start" and params.get("ephemeral", False)
                     for method, params in server.requests)
        assert bool(probes) == (config_outcome in ("thread-start", "unidentified"))
        assert server.closed_probes == probes == sum(method == "thread/unsubscribe" for method, _ in server.requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("larger_tool_floor", [False, True])
async def test_automatic_codex_attempt_reads_changed_effective_default(tmp_path, monkeypatch, larger_tool_floor):
    from unittest.mock import AsyncMock

    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.agent.token_counter import _discovered_context_limits

    class Server(_PromptProfileCodexServer):
        model = "gpt-5.5"

        async def request(self, method, params=None, *, timeout=120):
            if method == "config/read":
                return {"config": {"model": self.model}, "origins": {}, "layers": []}
            if method == "model/list":
                return {"data": [{"model": model, "hidden": False}
                                 for model in ("gpt-5.5", "gpt-5.4")], "nextCursor": None}
            return await super().request(method, params, timeout=timeout)

    adapter = CodexAdapter()
    server = adapter._client = Server()
    route = {
        **_scripted_route("openai:plan", adapter), "vendor": "openai", "model": "auto",
        "capabilities": adapter.provider_capabilities().to_dict(),
    }
    async with _booted_agent(tmp_path) as agent:
        service = agent.llm_service
        monkeypatch.setattr(service, "providers", [route])
        monkeypatch.setattr(service, "config", {**service.config, "route_priority": [route["name"]]})
        _install_attempt_profiles(service, monkeypatch, tmp_path)
        monkeypatch.setattr(agent, "check_solvency", AsyncMock(return_value=None))
        if larger_tool_floor:
            monkeypatch.setitem(_discovered_context_limits, "openai:plan/gpt-5.5", 64_000)
            monkeypatch.setitem(_discovered_context_limits, "openai:plan/gpt-5.4", 200_000)

        for model, preamble, governance in (
            ("gpt-5.5", "CODEX WIRE PROFILE", "COMPLEMENTARY"),
            ("gpt-5.4", "CHANGED CODEX DEFAULT PROFILE", "AUTHORITATIVE"),
        ):
            server.model = model
            server.requests.clear()
            if larger_tool_floor and model == "gpt-5.4":
                monkeypatch.setattr(agent, "_build_all_tools", lambda: [{"type": "function", "function": {
                    "name": "state_of_mind", "description": "Required schema " * 40_000,
                    "parameters": {"type": "object", "properties": {}},
                }}])
            question = ("Hello. MICA BLUE." if model == "gpt-5.5"
                        else "Check the current Codex selection.")
            chunks = [chunk async for chunk in agent.process_input_streaming(question, session_id="changed-default")]
            assert "ok" in "".join(chunk for chunk in chunks if isinstance(chunk, str))
            thread, = [params for method, params in server.requests if method == "thread/start"]
            turn, = [params for method, params in server.requests if method == "turn/start"]
            assert thread["model"] == model
            assert preamble in thread["developerInstructions"]
            assert f"Governance mode: {governance}" in json.dumps(turn)
            if model == "gpt-5.4":
                assert "MICA BLUE" in json.dumps(turn["input"])


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_codex_turn_admission_restart_renders_the_replacement_model(tmp_path, monkeypatch, streaming):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.llm.codex_app_server import CodexAppServerClient

    adapter = CodexAdapter()
    app = adapter._client = CodexAppServerClient(binary="fixture-codex", require_chatgpt_account=True)
    app._runtime_home = SimpleNamespace(name="first", cleanup=lambda: None)
    app._thread_cwd = tmp_path / "thread-cwd"
    app._initialized = True
    transport = _PromptProfileCodexServer()
    sent = []
    guarded_request = app.request

    async def request(method, params=None, **kwargs):
        if method == "turn/start" and app.thread_runtime == "first":
            app._runtime_home.name = "second"
            app._thread_cwd = tmp_path / "thread-cwd-second"
        return await guarded_request(method, params, **kwargs)

    async def rpc(method, params, *, timeout, on_write=None):
        assert on_write is None, "this turn carries no image, so no request carries on_write"
        runtime = app.thread_runtime
        model = "gpt-5.5" if runtime == "first" else "gpt-5.4"
        sent.append((runtime, method, params))
        if method == "model/list":
            return {"data": [{"model": model, "hidden": False}], "nextCursor": None}
        if method == "config/read":
            return {"config": {"model": model}, "origins": {}, "layers": []}
        result = await transport.request(method, params, timeout=timeout)
        if method == "thread/start":
            result["thread"].update(id=f"thread-{runtime}", environments=[])
            result.update(model=model, modelProvider="openai", cwd=params["cwd"])
        return result

    monkeypatch.setattr(app, "request", request)
    monkeypatch.setattr(app, "_request_unguarded", rpc)
    monkeypatch.setattr(app, "_direct_tool_catalog_file", lambda _: tmp_path / "catalog.json")
    monkeypatch.setattr(app, "iter_turn_events", transport.iter_turn_events)
    paid_attempts = []
    plan = {**_scripted_route("openai:plan", adapter), "vendor": "openai", "model": "auto",
            "capabilities": adapter.provider_capabilities().to_dict()}
    paid = {**_scripted_route("openai:api", _ProfileAttemptAdapter(
        paid_attempts, "openai:api", [attach_stop_reason(LLMResponse(content=FALLBACK), "stop")],
    )), "vendor": "openai", "model": "gpt-4o", "is_local": False, "is_cloud": True}
    async with _booted_agent(tmp_path) as agent:
        service = agent.llm_service
        _install_attempt_profiles(service, monkeypatch, tmp_path)
        monkeypatch.setattr(agent, "check_solvency", AsyncMock(return_value=None))
        monkeypatch.setattr(service, "providers", [plan, paid])
        monkeypatch.setattr(service, "config", {
            **service.config, "route_priority": [plan["name"], paid["name"]], "allow_paid_fallback": True,
        })
        outcome = await _run_turn(agent, "stream" if streaming else "invoke", "restart-at-turn")

    assert paid_attempts == []
    assert outcome["ok"] and "ok" in outcome["text"], outcome
    replacement_thread, = [params for runtime, method, params in sent
                           if runtime == "second" and method == "thread/start"]
    assert replacement_thread["model"] == "gpt-5.4"
    assert "CHANGED CODEX DEFAULT PROFILE" in replacement_thread["developerInstructions"]
    assert "CODEX WIRE PROFILE" not in replacement_thread["developerInstructions"]
    (runtime, turn), = [(runtime, params) for runtime, method, params in sent if method == "turn/start"]
    assert runtime == "second" and turn["model"] == "gpt-5.4"
    assert "Governance mode: AUTHORITATIVE" in json.dumps(turn)



@pytest.mark.asyncio
@pytest.mark.parametrize(("selector", "image_fixture"), [
    ("auto", False),
    ("warm-auto", False),
    ("warm-catalog-outage", False),
    ("warm-catalog-outage-invoke", False),
    ("warm-empty-catalog", False),
    ("hinted-auto", False),
    ("slow-alias", False),
    ("unmarked-auto", False),
    ("unmarked-plain", False),
    ("opus", False),
    ("claude-sonnet-4-6-latest", False),
    ("claude-unknown-latest", False),
    ("claude-unknown-stable", False),
    ("claude-ambiguous", False),
    ("claude-unknown-only", False),
    ("claude-sonnet-stable", False),
    ("claude-custom-pinned", False),
    ("claude-custom-pinned-durable", False),
    ("claude-test-wire", True),
])
async def test_cold_claude_plan_turn_pins_catalog_selection_before_render(
    tmp_path, monkeypatch, selector, image_fixture,
):
    from unittest.mock import AsyncMock

    from kestrel_sovereign.llm.claude_cli_adapter import ClaudeCliAdapter

    sdk_types = pytest.importorskip("claude_agent_sdk")
    expected_model, preamble, governance = {
        "opus": ("claude-plan-opus-resolved", "CLAUDE PLAN ALIAS PROFILE", "COMPLEMENTARY"),
        "hinted-auto": ("claude-plan-opus-resolved", "CLAUDE PLAN ALIAS PROFILE", "COMPLEMENTARY"),
        "unmarked-auto": ("claude-sonnet-4-6", None, None),
        "unmarked-plain": ("claude-sonnet-4-6", None, None),
        "claude-custom-pinned": ("claude-custom-pinned", None, None),
        "claude-custom-pinned-durable": ("claude-custom-pinned-durable", None, None),
    }.get(selector, ("claude-test-wire", "ANTHROPIC WIRE PROFILE", "REINFORCING"))
    requests = []
    catalog_reads = 0
    warm_catalog_outage = selector.startswith("warm-catalog-outage") or selector == "warm-empty-catalog"
    durable_pin = selector == "claude-custom-pinned-durable"
    current_default = "claude-test-wire"

    class Client:
        async def query(self, stream):
            requests[-1]["prompt"] = [row async for row in stream]

        async def receive_response(self):
            yield sdk_types.StreamEvent(
                uuid="text-event", session_id="fixture",
                event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": FALLBACK}},
            )
            yield sdk_types.AssistantMessage(
                content=[sdk_types.TextBlock(text=FALLBACK)], model=requests[-1]["model"],
            )
            yield sdk_types.ResultMessage(
                subtype="success", duration_ms=1, duration_api_ms=1,
                is_error=False, num_turns=1, session_id="fixture", stop_reason="end_turn",
            )

    @asynccontextmanager
    async def client(*args, **options):
        nonlocal catalog_reads
        if "model" in options:
            requests.append(options)
        else:
            catalog_reads += 1
            if selector == "warm-empty-catalog" and catalog_reads > 1:
                yield Client(), {"models": []}
                return
            if selector.startswith("claude-custom-pinned") or (warm_catalog_outage and catalog_reads == 2):
                raise RuntimeError("Synthetic catalog unavailable")
            if selector == "slow-alias":
                await asyncio.sleep(0.080)
        if selector in {"unmarked-auto", "unmarked-plain"}:
            yield Client(), {"models": [{"value": "claude-sonnet-4-6"}]}
            return
        if selector == "claude-unknown-only":
            yield Client(), {"models": [{"value": "claude-unknown-only"}]}
            return
        models = [{"value": "default", "resolvedModel": current_default}]
        if selector != "warm-auto" or current_default != "claude-test-wire":
            models += [
                {"value": "opus", "resolvedModel": "claude-plan-opus-resolved"},
                {"value": "claude-sonnet-4-6-latest", "resolvedModel": "claude-test-wire"},
                {"value": "claude-sonnet-stable", "resolvedModel": "claude-test-wire"},
                {"value": "claude-unknown-latest"},
                {"value": "claude-unknown-stable"},
                {"value": "claude-ambiguous", "resolvedModel": "claude-test-wire"},
                {"value": "claude-ambiguous", "resolvedModel": "claude-plan-opus-resolved"},
            ]
        yield Client(), {"models": models}

    adapter = ClaudeCliAdapter(selection_hints=("opus",) if selector == "hinted-auto" else ())
    monkeypatch.setattr(adapter, "_client", client)
    route_model = "claude-sonnet-4-6-latest" if selector == "slow-alias" else "auto"
    route = {**_scripted_route("anthropic:plan", adapter), "vendor": "anthropic", "model": route_model}
    if durable_pin:
        monkeypatch.setenv("KESTREL_CONTEXT_C_DURABLE_SALVAGE", "1")
    async with _booted_agent(tmp_path) as agent:
        service = agent.llm_service
        _install_attempt_profiles(service, monkeypatch, tmp_path)
        monkeypatch.setattr(agent, "check_solvency", AsyncMock(return_value=None))
        paid_attempts = []
        monkeypatch.setattr(service, "_route_catalogs", {}, raising=False)
        providers = [route]
        if selector in {"slow-alias", "unmarked-auto"} or warm_catalog_outage:
            metered = _ProfileAttemptAdapter(paid_attempts, "anthropic:api", [
                attach_stop_reason(LLMResponse(content=FALLBACK), "stop"),
            ])
            providers.append({**_scripted_route("anthropic:api", metered), "vendor": "anthropic", "model": "claude-api"})
        monkeypatch.setattr(service, "providers", providers)
        monkeypatch.setattr(service, "config", {
            **service.config, "route_priority": [provider["name"] for provider in providers],
            "discovery_route_deadline_seconds": 0.025, "allow_paid_fallback": True,
        })
        if durable_pin:
            from kestrel_sovereign.agent.token_counter import _discovered_context_limits

            monkeypatch.setitem(_discovered_context_limits, f"anthropic:plan/{selector}", 32_000)
            for ordinal in range(10):
                await agent.privacy_agent.add_conversation(
                    "user" if ordinal % 2 == 0 else "assistant",
                    f"Synthetic history row {ordinal}. " + "fixture history fragment " * 1400,
                    session_id="claude-plan-profile",
                )
        if image_fixture:
            from kestrel_sovereign.agent import token_counter

            monkeypatch.setattr(agent, "_resolve_eager_images", AsyncMock(return_value=[_large_test_png()]))
            monkeypatch.setitem(token_counter._discovered_context_limits, f"anthropic:plan/{expected_model}", 200_000)
        async def run_turn():
            if selector == "warm-catalog-outage-invoke":
                outcome = await _run_turn(agent, "invoke", "claude-plan-profile")
                assert outcome["ok"] and FALLBACK in outcome["text"], outcome
                return
            chunks = [chunk async for chunk in agent.process_input_streaming(
                "Check the Claude Plan request.", session_id="claude-plan-profile",
                model_override=(None if warm_catalog_outage or selector in {
                    "auto", "warm-auto", "hinted-auto", "slow-alias", "unmarked-auto",
                } else f"anthropic:plan/{selector}"),
                attachments=[{"id": "fixture"}] if image_fixture else None,
            )]
            assert FALLBACK in "".join(chunk for chunk in chunks if isinstance(chunk, str))

        if selector in {"warm-auto", "unmarked-plain"} or warm_catalog_outage:
            await service._build_route_catalogs()
            service._resolve_auto_providers([])
        if selector == "warm-catalog-outage-invoke":
            adapter.invalidate_model_catalog()
            assert adapter.current_catalog_models() == []
        if selector == "unmarked-plain":
            async with agent._turn_lifecycle():
                assert FALLBACK == await service.get_response("Fixture instructions", "Fixture request")
            request, = requests
            assert request["model"] == expected_model
            return
        if selector in {"claude-unknown-latest", "claude-unknown-stable", "claude-ambiguous", "claude-unknown-only"}:
            from kestrel_sovereign.llm.service import ModelNotAvailableForRoute
            from kestrel_sovereign.llm.streaming import LLMStreamingError

            with pytest.raises((ModelNotAvailableForRoute, LLMStreamingError), match=selector):
                await run_turn()
            assert requests == []
            return
        await run_turn()
        assert paid_attempts == []
        if selector in {"auto", "unmarked-auto", "slow-alias"} or warm_catalog_outage:
            assert catalog_reads == (2 if warm_catalog_outage else 1)
        if selector == "warm-empty-catalog":
            await run_turn()
            assert paid_attempts == [] and catalog_reads == 3
            assert [request["model"] for request in requests] == [expected_model, expected_model]
            assert all(preamble in request["system_prompt"] for request in requests)
            return
        if selector == "warm-auto":
            current_default = "claude-plan-opus-resolved"
            await run_turn()
            first, second = requests
            assert first["model"] == "claude-test-wire"
            assert "ANTHROPIC WIRE PROFILE" in first["system_prompt"]
            assert second["model"] == "claude-plan-opus-resolved"
            assert "CLAUDE PLAN ALIAS PROFILE" in second["system_prompt"]
            assert "Governance mode: COMPLEMENTARY" in json.dumps(second["prompt"])
            assert route["model"] == "auto"
            return
    if durable_pin:
        assert len(requests) > 1
        request, = [receipt for receipt in requests if "Check the Claude Plan request." in json.dumps(receipt["prompt"])]
    else:
        request, = requests
    assert request["model"] == expected_model
    if durable_pin:
        transcript = json.dumps(request["prompt"])
        assert "Synthetic history row 0" not in transcript
        assert "Synthetic history row 9" in transcript
    if preamble:
        assert preamble in request["system_prompt"]
        assert f"Governance mode: {governance}" in json.dumps(request["prompt"])
    if image_fixture:
        blocks = request["prompt"][0]["message"]["content"]
        images = [block for block in blocks if block["type"] == "image"]
        assert len(images) == 1
        assert images[0]["source"]["media_type"] == "image/png"
        assert len(images[0]["source"]["data"]) > 900_000
        assert any("Check the Claude Plan request." in block.get("text", "") for block in blocks)
