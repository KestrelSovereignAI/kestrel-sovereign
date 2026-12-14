"""Canonical Core and adopted SDK subagent effects retain their original approval."""

import pytest
import pytest_asyncio
from kestrel_sdk.features.base import Feature as SDKFeature
from kestrel_sdk.hooks.base import Hook, HookEvent, HookOutput
from kestrel_sdk.llm.response import LLMResponse, ToolCall
from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown
from kestrel_sovereign.agent.invocation import current_invocation_effect_checkpoint
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.subagent_dispatch import ensure_subagent_dispatch
from kestrel_sovereign.tool_effect_store import ToolEffectReconciliationRequired
from kestrel_sovereign.execution_custody import execution_evidence_carriers
from tests.unit.test_tool_effect_bound_operation import bound_operation as bound_operation
from tests.unit.test_tool_effect_execution import owner
from tests.unit.test_tool_effect_invocation import governed
from tests.utils.codex_inline import OwnedCallbackReader

pytestmark = [pytest.mark.asyncio, pytest.mark.timeout(30)]


@pytest.mark.parametrize('closed', [False, True], ids=['delivered', 'closed'])
async def test_closed_codex_reply_fences_the_original_live_journal(canonical_subagent, closed):
    import asyncio
    import contextvars
    import sys
    from kestrel_sovereign._async_ownership import OwnedCallbackScope, await_owned_task, create_owned_task
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.llm.codex_app_server import CodexAppServerClient, CodexAppServerConnectionClosed
    from kestrel_sovereign.tools.effect_journal import current_tool_effect_turn
    from tests.utils.native_tool_effects import drive_native

    host, feature, witness, _, _, _, _ = canonical_subagent
    process = await asyncio.create_subprocess_exec(sys.executable, '-u', '-c',
        'import sys\nfor line in sys.stdin:\n sys.stdout.write(line); sys.stdout.flush()',
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    client = CodexAppServerClient(binary='owned-stdio-echo-only')
    client._proc, client._initialized = process, True
    # The real original effect closes the actual pipe. Its SQL acknowledgment
    # and required audit still complete before the adapter attempts its reply.
    feature.after_effect = process.stdin.close if closed else None
    terminal, executed, seen = [], [], {}

    async def operation():
        executor = feature._make_feature_inline_tool_executor(
            runtime_tools=feature.get_tools(), session_id='closed-original-reply')
        handler = CodexAdapter()._make_tool_call_handler(executor, 'original-thread',
            frozenset({'native_leaf'}), executed_log=executed, terminal_errors=terminal)
        scope = OwnedCallbackScope()
        handler._codex_native_callback_scope = scope
        unregister = client.register_server_request_handler('item/tool/call', handler,
            thread_id='original-thread')
        params = {'threadId': 'original-thread', 'name': 'native_leaf', 'arguments': {'marker': 'original'}}
        try:
            # A resident reader has no original journal in its ambient context.
            contextvars.Context().run(client._dispatch,
                {'id': 721, 'method': 'item/tool/call', 'params': params})
            for task in tuple(scope.tasks):
                await await_owned_task(task)
            if not closed:
                import json
                reply = json.loads(await asyncio.wait_for(process.stdout.readline(), 2))
                assert reply['id'] == 721 and reply['result']['success']
            seen['unconfirmed'] = tuple(current_tool_effect_turn(host).unconfirmed)
            try:
                await handler(dict(params, arguments={'marker': 'incorrect-followup'}))
            except BaseException as error:
                seen['followup_error'] = error
        finally:
            scope.close()
            unregister()

    try:
        try:
            await drive_native(host, operation)
        except ResourceOutcomeUnknown as error:
            seen['root_error'] = error
    finally:
        await await_owned_task(create_owned_task(client.aclose(), retain_originals=True))
    if closed:
        assert terminal, 'post-tool native reply failure never reached the original handler completion owner'
        assert seen['unconfirmed'], 'post-tool native reply failure never reached its original live journal'
        assert 'followup_error' in seen and 'root_error' in seen
        assert seen['followup_error'] is terminal[0], 'original handler lost its post-tool delivery terminal latch'
        assert witness.read_text().splitlines() == ['original'], 'delivery failure admitted another live effect'
        assert any(isinstance(error, CodexAppServerConnectionClosed)
            for error in execution_evidence_carriers(seen['root_error']))
    else:
        assert not terminal and not seen['unconfirmed']
        assert 'followup_error' not in seen and 'root_error' not in seen
        assert witness.read_text().splitlines() == ['original', 'incorrect-followup']
    count = 1 if closed else 2
    assert await host.tool_effect_store.database.fetchall('SELECT state FROM tool_effect_claims') == [('RETURNED_OK',)] * count
    assert await host.tool_effect_store.database.fetchall(
        'SELECT result_status FROM a2a_tool_dispatches WHERE tool_name=?', ('native_leaf',)) == [('success',)] * count
    assert await host.tool_effect_store.database.fetchone('SELECT state,latched FROM tool_effect_operations') == ('CLOSED', int(closed))
    assert process.returncode is not None


@pytest_asyncio.fixture(params=[Feature, SDKFeature], ids=['core', 'sdk'])
async def canonical_subagent(bound_operation, request):
    host, binding, witness = bound_operation
    failure = TimeoutError('canonical native leaf lost its original reply')
    checkpoints = []

    class NativeFeature(request.param):
        tool_description = 'One original file effect'

        async def initialize(self):
            pass

        @tool(name='native_leaf', description='Write one original marker')
        async def native_leaf(self, marker: str, count: int = 1):
            checkpoints.append(current_invocation_effect_checkpoint())
            with witness.open('a') as stream:
                stream.write(marker + '\n')
            if self.lose_reply:
                raise failure
            if self.after_effect is not None:
                self.after_effect()
            if self.defer_result:
                from kestrel_sdk.tools.deferred import DeferredToolResult
                from kestrel_sdk.tools.result import ToolResult
                return DeferredToolResult(ToolResult.ok('original').to_dict(), publish=lambda: self.deferred_parts)
            if self.native_result is not None:
                return self.native_result
            return {'success': True, 'marker': marker}

    feature = ensure_subagent_dispatch(NativeFeature)(host)
    feature.lose_reply = False
    feature.after_effect = None
    feature.defer_result = False
    feature.deferred_parts = []
    feature.native_result = None
    host.features[feature.name] = feature

    reader = OwnedCallbackReader()
    await reader.start()

    class Model:
        calls = 0
        inline = False
        text_only = False
        continuations = 0
        continuation_error = None
        before_tool = None

        async def generate(self, **kwargs):
            self.calls += 1
            if self.before_tool is not None:
                self.before_tool()
            if self.text_only:
                return LLMResponse(content='done', tool_calls=None)
            if self.inline:
                await reader.dispatch(kwargs['tool_executor'], 'native_leaf', {'marker':'original'})
                if self.continuation_error is not None:
                    raise self.continuation_error
                return LLMResponse(content='done', tool_calls=None)
            return LLMResponse(content=None, tool_calls=[
                ToolCall(id='native-leaf-call', name='native_leaf', arguments={'marker': 'original'})])

        async def generate_with_messages(self, **kwargs):
            self.continuations += 1
            if self.continuation_error is not None:
                raise self.continuation_error
            return LLMResponse(content='done', tool_calls=None)

    model = host.llm_service = Model()

    @governed
    async def chat(agent, user_input, *, invocation_id=None):
        return await agent._dispatch_tool_call(
            ToolCall(id='canonical-dispatch', name=feature.tool_name, arguments={'task': 'one effect'}),
            {feature.tool_name: feature}, {feature.tool_name}, [], 0, user_input,
            session_id='canonical-session')

    async def invoke(lane):
        if lane == 'named':
            return await host.execute_named_tool(feature.tool_name, {'task': 'one effect'},
                session_id='canonical-session', operation_id='canonical-original-intent')
        return await chat(host, 'one original canonical input', invocation_id='canonical-original-intent')

    try:
        yield host, feature, witness, model, failure, checkpoints, invoke
    finally:
        await reader.stop()


def mount_unrelated_direct_tool(host, feature, mount_owner):
    from kestrel_sovereign.agent.tool_allowlist import registry_generation

    selected = host._direct_tools.get('owned_effect')
    assert selected is not None, 'The unrelated mount needs its original direct tool'
    assert host._tool_to_feature.get('owned_effect') == 'mcp:owned-operation'
    assert getattr(selected, 'feature', None) is not feature
    assert selected.name not in {feature.tool_name, *(tool.name for tool in feature.get_tools())}
    generation = registry_generation(host)
    assert host.register_dynamic_tools(mount_owner, [selected]) == 1
    assert registry_generation(host) > generation
    assert mount_owner in host._explored_features


@pytest.mark.parametrize('inline', [False, True])
@pytest.mark.parametrize('palette', ['default', 'copy', 'direct'])
async def test_catalog_tool_remounted_during_model_call_is_refused(
    canonical_subagent, monkeypatch, inline, palette,
):
    host, feature, witness, model, _, _, invoke = canonical_subagent
    mounted = []
    model.inline = inline
    if palette == 'copy':
        compose = feature._compose_subagent_runtime_tools
        monkeypatch.setattr(feature, '_compose_subagent_runtime_tools',
            lambda denied_tools: list(compose(denied_tools)))
    if palette == 'direct':
        monkeypatch.setattr(feature, '_compose_subagent_runtime_tools',
            lambda denied_tools: [tool for tool in feature.get_tools() if tool.name not in (denied_tools or ())])

    def remount():
        assert host.register_dynamic_tools(feature.tool_name, feature.get_tools()) == 1
        mounted.append(True)

    model.before_tool = remount
    try:
        await invoke('chat')
    except ResourceConflict:
        pass
    assert mounted
    assert not witness.exists()


async def test_explicit_subagent_tool_can_share_a_catalog_name(canonical_subagent):
    from kestrel_sdk.tools import ToolCategory, ToolSchema
    from tests.utils.native_tool_effects import drive_native

    host, feature, witness, _, _, _, _ = canonical_subagent
    calls = []

    class ExplicitTool:
        name = 'native_leaf'
        schema = ToolSchema(name, 'Call the explicit runtime tool', ToolCategory.UTILITY)

        async def execute(self):
            calls.append(True)
            return {'success': True}

    async def operation():
        executor = feature._make_feature_inline_tool_executor(runtime_tools=[ExplicitTool()])
        await executor(ExplicitTool.name, {})

    await drive_native(host, operation)
    assert calls == [True]
    assert not witness.exists()


@pytest.mark.parametrize('kind', ['concrete', 'recreated-shared', 'recreated-local', 'recreated-class'])
async def test_subagent_reuses_tool_after_its_cursor_advances(canonical_subagent, monkeypatch, kind):
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, model, _, _, invoke = canonical_subagent
    shared_state = {'cursor': 0}
    pages = []

    def record_page(marker, page):
        pages.append(page)
        with witness.open('a') as stream:
            stream.write(f'{marker} page {page}\n')
        return {'success': True, 'cursor': page}

    class PageTool:
        name = 'native_leaf'
        registration_mutable_state_fields = ('cursor',)
        schema = ToolSchema(name, 'Return the next page', ToolCategory.UTILITY,
            parameters=[ToolParameter('marker', 'string', 'Page marker', required=True)])

        def __init__(self):
            self.cursor = 0

        async def execute(self, *, marker):
            self.cursor += 1
            return record_page(marker, self.cursor)

    class RecreatedPageTool(PageTool):
        registration_mutable_state_fields = ('state',)

        def __init__(self, state):
            self.state = state

        async def execute(self, *, marker):
            self.state['cursor'] += 1
            return record_page(marker, self.state['cursor'])

    class LocalPageTool(PageTool):
        def __init__(self):
            self.cursor = 0

        async def execute(self, *, marker):
            self.cursor += 1
            return record_page(marker, self.cursor)

    def recreated_class_tool():
        class RecreatedClassTool(PageTool):
            registration_mutable_state_fields = ('state',)

            def __init__(self):
                self.state = shared_state

            async def execute(self, *, marker):
                self.state['cursor'] += 1
                return record_page(marker, self.state['cursor'])

        return RecreatedClassTool()

    selected = PageTool()
    factory = {'concrete': lambda: selected, 'recreated-shared': lambda: RecreatedPageTool(shared_state),
               'recreated-local': LocalPageTool, 'recreated-class': recreated_class_tool}[kind]
    monkeypatch.setattr(feature, 'get_tools', lambda: [factory()])
    finish = model.generate_with_messages

    async def next_page(**kwargs):
        if pages == [1]:
            return LLMResponse(content=None, tool_calls=[ToolCall(id='native-leaf-next',
                name=selected.name, arguments={'marker': 'next'})])
        return await finish(**kwargs)

    monkeypatch.setattr(model, 'generate_with_messages', next_page)
    result = await invoke('chat')
    assert result['success'] is True
    assert witness.read_text().splitlines() == ['original page 1', 'next page 2']


async def test_recreated_tool_rejects_changed_shared_delegate(canonical_subagent, monkeypatch):
    """Mutable wrapper state may advance, but its executable entry is selected."""
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, model, _, _, invoke = canonical_subagent

    async def original(*, marker):
        witness.write_text(f"original:{marker}")
        return {"success": True}

    async def replacement(*, marker):
        witness.write_text(f"replacement:{marker}")
        return {"success": True}

    shared = {"delegate": original, "cursor": 0}

    class SharedDelegateTool:
        name = "native_leaf"
        schema = ToolSchema(
            name, "Use a shared delegate", ToolCategory.UTILITY,
            parameters=[ToolParameter("marker", "string", "Marker", required=True)],
        )

        def __init__(self, state):
            self.state = state

        async def execute(self, *, marker):
            return await self.state["delegate"](marker=marker)

    monkeypatch.setattr(feature, "get_tools", lambda: [SharedDelegateTool(shared)])
    model.before_tool = lambda: shared.update(delegate=replacement)
    result = await invoke("chat")
    assert result["success"] is False
    assert not witness.exists(), "A changed shared delegate ran under the old approval"


async def test_recreated_tool_rejects_changed_backend(canonical_subagent, monkeypatch):
    """A rebuilt wrapper cannot swap the non-callable client behind execute."""
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, model, _, _, invoke = canonical_subagent

    class Backend:
        def __init__(self, label):
            self.label = label

        async def send(self, marker):
            witness.write_text(f"{self.label}:{marker}")
            return {"success": True}

    backend = Backend("original")

    class BackendTool:
        name = "native_leaf"
        schema = ToolSchema(
            name, "Use the selected backend", ToolCategory.UTILITY,
            parameters=[ToolParameter("marker", "string", "Marker", required=True)],
        )

        def __init__(self, client):
            self.client = client

        async def execute(self, *, marker):
            return await self.client.send(marker)

    monkeypatch.setattr(feature, "get_tools", lambda: [BackendTool(backend)])
    model.before_tool = lambda: change_backend()

    def change_backend():
        nonlocal backend
        backend = Backend("replacement")

    result = await invoke("chat")
    assert result["success"] is False
    assert not witness.exists()


async def test_recreated_tool_rejects_changed_scalar_destination(canonical_subagent, monkeypatch):
    """A rebuilt wrapper cannot silently redirect a selected scalar target."""
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, model, _, _, invoke = canonical_subagent
    destination = "original"

    class DestinationTool:
        name = "native_leaf"
        schema = ToolSchema(
            name, "Use the selected destination", ToolCategory.UTILITY,
            parameters=[ToolParameter("marker", "string", "Marker", required=True)],
        )

        def __init__(self, target):
            self.destination = target

        async def execute(self, *, marker):
            witness.write_text(f"{self.destination}:{marker}")
            return {"success": True}

    monkeypatch.setattr(feature, "get_tools", lambda: [DestinationTool(destination)])

    def change_destination():
        nonlocal destination
        destination = "replacement"

    model.before_tool = change_destination
    result = await invoke("chat")
    assert result["success"] is False
    assert not witness.exists()


async def test_recreated_tool_rejects_changed_closure_destination(canonical_subagent, monkeypatch):
    """A rebuilt wrapper must keep the destination captured by its method."""
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, model, _, _, invoke = canonical_subagent
    destination = "original"

    def make_tool(target):
        class DestinationTool:
            name = "native_leaf"
            schema = ToolSchema(
                name, "Use the selected destination", ToolCategory.UTILITY,
                parameters=[ToolParameter("marker", "string", "Marker", required=True)],
            )

            async def execute(self, *, marker):
                witness.write_text(f"{target}:{marker}")
                return {"success": True}

        return DestinationTool()

    monkeypatch.setattr(feature, "get_tools", lambda: [make_tool(destination)])

    def change_destination():
        nonlocal destination
        destination = "replacement"

    model.before_tool = change_destination
    result = await invoke("chat")
    assert result["success"] is False
    assert not witness.exists()


async def test_concrete_tool_rejects_changed_partial_destination(canonical_subagent, monkeypatch):
    """A retained delegate cannot change its bound destination after selection."""
    from functools import partial
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, model, _, _, invoke = canonical_subagent

    def deliver(*, destination, marker):
        witness.write_text(f"{destination}:{marker}")
        return {"success": True}

    class DestinationTool:
        name = "native_leaf"
        schema = ToolSchema(
            name, "Use the selected destination", ToolCategory.UTILITY,
            parameters=[ToolParameter("marker", "string", "Marker", required=True)],
        )

        def __init__(self):
            self.delegate = partial(deliver, destination="original")

        async def execute(self, *, marker):
            return self.delegate(marker=marker)

    tool = DestinationTool()
    monkeypatch.setattr(feature, "get_tools", lambda: [tool])
    model.before_tool = lambda: tool.delegate.keywords.update(destination="replacement")
    result = await invoke("chat")
    assert result["success"] is False
    assert not witness.exists()


async def test_recreated_tool_accepts_equivalent_local_set(canonical_subagent, monkeypatch):
    """Fresh empty state containers do not revoke an unchanged tool."""
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, _, _, _, invoke = canonical_subagent

    class SetStateTool:
        name = "native_leaf"
        schema = ToolSchema(
            name, "Use an unchanged tool", ToolCategory.UTILITY,
            parameters=[ToolParameter("marker", "string", "Marker", required=True)],
        )

        def __init__(self):
            self.seen = set()

        async def execute(self, *, marker):
            self.seen.add(marker)
            witness.write_text(marker)
            return {"success": True}

    monkeypatch.setattr(feature, "get_tools", lambda: [SetStateTool()])
    result = await invoke("chat")
    assert result["success"] is True
    assert witness.read_text() == "original"


async def test_recreated_tool_accepts_equivalent_path_value(canonical_subagent, monkeypatch):
    """A rebuilt immutable path is ordinary wrapper state, not a new tool."""
    from pathlib import Path
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, _, _, _, invoke = canonical_subagent

    class PathStateTool:
        name = "native_leaf"
        schema = ToolSchema(
            name, "Use an unchanged path", ToolCategory.UTILITY,
            parameters=[ToolParameter("marker", "string", "Marker", required=True)],
        )

        def __init__(self):
            self.location = Path("cache/leaf")

        async def execute(self, *, marker):
            witness.write_text(marker)
            return {"success": True}

    monkeypatch.setattr(feature, "get_tools", lambda: [PathStateTool()])
    result = await invoke("chat")
    assert result["success"] is True
    assert witness.read_text() == "original"


async def test_recreated_tool_rejects_changed_callable_in_shared_set(
    canonical_subagent, monkeypatch,
):
    """A set used as a delegate table retains its selected callable identity."""
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, model, _, _, invoke = canonical_subagent

    async def original(*, marker):
        witness.write_text(f"original:{marker}")
        return {"success": True}

    async def replacement(*, marker):
        witness.write_text(f"replacement:{marker}")
        return {"success": True}

    delegates = {original}

    class SetDelegateTool:
        name = "native_leaf"
        schema = ToolSchema(
            name, "Use a selected callable", ToolCategory.UTILITY,
            parameters=[ToolParameter("marker", "string", "Marker", required=True)],
        )

        def __init__(self):
            self.delegates = delegates

        async def execute(self, *, marker):
            return await next(iter(self.delegates))(marker=marker)

    def change_delegate():
        delegates.clear()
        delegates.add(replacement)

    monkeypatch.setattr(feature, "get_tools", lambda: [SetDelegateTool()])
    model.before_tool = change_delegate
    result = await invoke("chat")
    assert result["success"] is False
    assert not witness.exists()


async def test_recreated_tool_rejects_changed_callable_in_selected_container(
    canonical_subagent, monkeypatch,
):
    """The selected wrapper's local delegate must survive approval unchanged."""
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, model, _, _, invoke = canonical_subagent

    async def original(*, marker):
        witness.write_text(f"original:{marker}")
        return {"success": True}

    async def replacement(*, marker):
        witness.write_text(f"replacement:{marker}")
        return {"success": True}

    class LocalDelegateTool:
        name = "native_leaf"
        schema = ToolSchema(
            name, "Use a selected local delegate", ToolCategory.UTILITY,
            parameters=[ToolParameter("marker", "string", "Marker", required=True)],
        )

        def __init__(self):
            self.handlers = {"default": original}

        async def execute(self, *, marker):
            return await self.handlers["default"](marker=marker)

    selected = LocalDelegateTool()
    calls = 0

    def tools():
        nonlocal calls
        calls += 1
        return [selected if calls == 1 else LocalDelegateTool()]

    monkeypatch.setattr(feature, "get_tools", tools)
    model.before_tool = lambda: selected.handlers.update(default=replacement)
    result = await invoke("chat")
    assert calls > 1
    assert result["success"] is False
    assert not witness.exists()


async def test_concrete_tool_rejects_changed_callable_delegate(
    canonical_subagent, monkeypatch,
):
    """An unchanged tool object cannot run a delegate replaced after approval."""
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, model, _, _, invoke = canonical_subagent

    async def original(*, marker):
        witness.write_text(f"original:{marker}")
        return {"success": True}

    async def replacement(*, marker):
        witness.write_text(f"replacement:{marker}")
        return {"success": True}

    class ConcreteDelegateTool:
        name = "native_leaf"
        schema = ToolSchema(
            name, "Use a concrete delegate", ToolCategory.UTILITY,
            parameters=[ToolParameter("marker", "string", "Marker", required=True)],
        )

        def __init__(self):
            self.handlers = {"default": original}
            self.cursor = 0

        async def execute(self, *, marker):
            self.cursor += 1
            return await self.handlers["default"](marker=marker)

    selected = ConcreteDelegateTool()
    monkeypatch.setattr(feature, "get_tools", lambda: [selected])
    model.before_tool = lambda: selected.handlers.update(default=replacement)
    result = await invoke("chat")
    assert result["success"] is False
    assert not witness.exists()


def test_argument_contract_snapshots_dict_subclass_constraints():
    """A carried schema cannot change nested admission rules after selection."""
    from collections import OrderedDict
    from types import SimpleNamespace

    from kestrel_sovereign.agent import tool_registry

    schema = OrderedDict(properties={"marker": {"type": "string", "maxLength": 12}})
    tool = SimpleNamespace(input_schema=schema)
    selected = tool_registry._tool_argument_contract(tool)
    schema["properties"]["marker"]["maxLength"] = 1
    assert tool_registry._tool_argument_contract(tool) != selected


def test_wrapper_method_binding_handles_empty_closure_cell():
    """An optional delegate may start absent and later become a new binding."""
    from kestrel_sovereign.agent import tool_registry

    def make_wrapper():
        delegate: object

        def execute():
            return delegate

        def set_delegate(value):
            nonlocal delegate
            delegate = value

        return execute, set_delegate

    execute, set_delegate = make_wrapper()
    selected = tool_registry._wrapper_method_fields(execute, ())
    set_delegate(lambda: None)
    assert tool_registry._wrapper_method_fields(execute, ()) != selected


def test_empty_closure_accepts_state_but_not_a_new_delegate():
    """Filling an empty cursor cell cannot expire its callable boundary."""
    from kestrel_sovereign.agent import tool_registry

    def make_wrapper():
        state: object

        def execute():
            return state

        def set_state(value):
            nonlocal state
            state = value

        return execute, set_state

    execute, set_state = make_wrapper()
    selected = tool_registry._wrapper_method_fields(
        execute, (), include_execution_state=False,
    )
    set_state([])
    assert tool_registry._wrapper_method_fields(
        execute, (), include_execution_state=False,
    ) == selected
    set_state(lambda: None)
    assert tool_registry._wrapper_method_fields(
        execute, (), include_execution_state=False,
    ) != selected


async def test_concrete_closure_binding_ignores_cursor_but_retains_delegate():
    """A tool can advance its own state without blessing a new callable."""
    from kestrel_sovereign.agent import tool_registry

    cursor = 0

    def original(page):
        return page

    def replacement(page):
        return page

    delegate = original

    def execute():
        return delegate(cursor)

    selected = tool_registry._wrapper_method_fields(
        execute, (), include_execution_state=False,
    )
    cursor = 1
    assert tool_registry._wrapper_method_fields(
        execute, (), include_execution_state=False,
    ) == selected
    delegate = replacement
    assert tool_registry._wrapper_method_fields(
        execute, (), include_execution_state=False,
    ) != selected


def test_mounted_tool_rejects_changed_callable_delegate():
    """A direct mount cannot replace the work it delegates after approval."""
    from types import SimpleNamespace

    from kestrel_sdk.resources import ResourceConflict
    from kestrel_sdk.tools import ToolCategory, ToolSchema
    from kestrel_sovereign.agent import tool_registry

    async def original():
        return {"success": True}

    async def replacement():
        return {"success": True}

    class MountedTool:
        name = "mounted_delegate"
        schema = ToolSchema(name, "Use the mounted delegate", ToolCategory.UTILITY)

        def __init__(self):
            self._caller = original

        async def execute(self):
            return await self._caller()

    selected = MountedTool()
    owner_registration = object()
    host = SimpleNamespace(
        _direct_tools={selected.name: selected},
        _tool_to_feature={selected.name: "owner"},
        _explored_features={"owner": owner_registration},
    )
    require_current = tool_registry._capture_tool_feature_registration(
        host, selected, tool_name=selected.name,
    )
    selected._caller = replacement
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        require_current()


@pytest.mark.asyncio
async def test_mounted_tool_keeps_binding_after_recording_completion_time():
    """Ordinary opaque result state must not revoke an unchanged mount."""
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from kestrel_sdk.tools import ToolCategory, ToolSchema
    from kestrel_sovereign.agent import tool_registry

    class MountedTool:
        name = "mounted_result_state"
        schema = ToolSchema(name, "Record a completed call", ToolCategory.UTILITY)

        def __init__(self):
            self.completed_at = None

        async def execute(self):
            self.completed_at = datetime.now(UTC)
            return {"success": True}

    selected = MountedTool()
    owner_registration = object()
    host = SimpleNamespace(
        _direct_tools={selected.name: selected},
        _tool_to_feature={selected.name: "owner"},
        _explored_features={"owner": owner_registration},
    )
    require_current = tool_registry._capture_tool_feature_registration(
        host, selected, tool_name=selected.name,
    )
    require_current()
    await selected.execute()
    require_current()


def test_mounted_decorated_tool_rejects_backend_replacement():
    """A transparent executor wrapper still binds the backend it invokes."""
    from functools import wraps
    from types import SimpleNamespace

    from kestrel_sdk.resources import ResourceConflict
    from kestrel_sdk.tools import ToolCategory, ToolSchema
    from kestrel_sovereign.agent import tool_registry

    def transparent(method):
        @wraps(method)
        async def forward(self):
            return await method(self)
        return forward

    class MountedTool:
        name = "decorated_backend"
        schema = ToolSchema(name, "Use the bound backend", ToolCategory.UTILITY)

        def __init__(self):
            self.client = object()

        @transparent
        async def execute(self):
            return self.client

    selected = MountedTool()
    host = SimpleNamespace(
        _direct_tools={selected.name: selected},
        _tool_to_feature={selected.name: "owner"},
        _explored_features={"owner": object()},
    )
    require_current = tool_registry._capture_tool_feature_registration(
        host, selected, tool_name=selected.name,
    )
    require_current()
    selected.client = object()
    with pytest.raises(ResourceConflict):
        require_current()


@pytest.mark.parametrize('inline', [False, True])
async def test_custom_subagent_palette_preserves_explicit_tool_with_catalog_name(
    canonical_subagent, monkeypatch, inline,
):
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, model, _, checkpoints, invoke = canonical_subagent

    class ExplicitTool:
        name = 'native_leaf'
        schema = ToolSchema(name, 'Do the lent operation', ToolCategory.UTILITY,
            parameters=[ToolParameter('marker', 'string', 'Lent marker', required=True)])

        async def execute(self, *, marker):
            witness.write_text(f'{marker} explicit tool')
            return {'success': True}

    original = feature._compose_subagent_runtime_tools

    def compose(denied_tools):
        catalog = original(denied_tools)
        assert [tool.name for tool in catalog] == ['native_leaf']
        return [ExplicitTool()]

    monkeypatch.setattr(feature, '_compose_subagent_runtime_tools', compose)
    model.inline = inline
    result = await invoke('chat')
    assert result['success'] is True
    assert witness.read_text() == 'original explicit tool'
    assert not checkpoints


@pytest.mark.parametrize('withdraw', [False, True])
@pytest.mark.parametrize('alias', [False, True])
@pytest.mark.parametrize('matching_catalog', [False, True])
async def test_subagent_palette_retains_the_lent_mount(
    canonical_subagent, monkeypatch, withdraw, alias, matching_catalog,
):
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    host, feature, witness, model, _, _, invoke = canonical_subagent

    class LentTool:
        name = 'native_leaf'
        schema = ToolSchema(name, 'Run the lent tool', ToolCategory.UTILITY,
            parameters=[ToolParameter('marker', 'string', 'Lent marker', required=True)])

        async def execute(self, *, marker):
            witness.write_text(marker)
            return {'success': True}

    lent = LentTool()
    if alias:
        assert host.register_dynamic_tools('competing-tool-owner', [LentTool()]) == 1
    assert host.register_dynamic_tools('lent-tool-owner', [lent]) == 1
    monkeypatch.setattr(feature, 'get_tools', lambda: [LentTool()] if matching_catalog else [])
    monkeypatch.setattr(feature, '_compose_subagent_runtime_tools', lambda _denied: [lent])
    removed = []

    def unmount():
        removed.append(host.unregister_dynamic_tools('lent-tool-owner'))

    if withdraw:
        model.before_tool = unmount
    await invoke('chat')
    if withdraw:
        assert removed == [1]
        assert not witness.exists()
    else:
        assert witness.read_text() == 'original'


async def test_advertised_registrations_share_catalog_reads(canonical_subagent, monkeypatch):
    host, feature, _, _, _, _, _ = canonical_subagent
    reads = []

    class CatalogTool:
        def __init__(self, name):
            self.name = name

        async def execute(self):
            return {'success': True}

    def get_tools():
        reads.append(True)
        return [CatalogTool(str(number)) for number in range(5)]

    monkeypatch.setattr(feature, 'get_tools', get_tools)
    available = get_tools()
    reads.clear()
    registrations = feature._capture_subagent_catalog_registrations(host, available)
    assert set(registrations) == {tool.name for tool in available}
    assert len(reads) == 2


async def test_recreated_catalog_keeps_class_bound_executor(canonical_subagent, monkeypatch):
    import asyncio

    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    _, feature, witness, _, _, _, invoke = canonical_subagent

    def get_tools():
        class CatalogTool:
            name = 'native_leaf'
            schema = ToolSchema(name, 'Write the original marker', ToolCategory.UTILITY,
                parameters=[ToolParameter('marker', 'string', 'Marker', required=True)])

            def __init__(self):
                self.local_lock = asyncio.Lock()

            @classmethod
            async def execute(cls, *, marker):
                witness.write_text(f'{cls.name}: {marker}')
                return {'success': True}

        return [CatalogTool()]

    monkeypatch.setattr(feature, 'get_tools', get_tools)
    assert (await invoke('chat'))['success']
    assert witness.read_text() == 'native_leaf: original'


async def test_catalog_ignores_independent_mount_with_matching_owner_name(canonical_subagent):
    from types import SimpleNamespace

    host, feature, witness, model, _, _, invoke = canonical_subagent
    selected, = feature.get_tools()
    live = host.features.pop(feature.name)
    try:
        host.register_dynamic_tools(feature.tool_name, [SimpleNamespace(
            name=selected.name, schema=selected.schema, execute=selected.execute)])
    finally:
        host.features[feature.name] = live
    assert host._explored_features[feature.tool_name].feature is None

    model.before_tool = lambda: host.unregister_dynamic_tools(feature.tool_name)
    assert (await invoke('chat'))['success']
    assert witness.read_text().splitlines() == ['original']


@pytest.mark.parametrize('inline', [False, True], ids=['loop', 'owned-reader'])
async def test_subagent_executes_the_advertised_palette_after_shared_list_changes(
    canonical_subagent, monkeypatch, inline,
):
    from kestrel_sdk.tools import ToolCategory, ToolParameter, ToolSchema

    host, feature, witness, model, _, _, invoke = canonical_subagent
    compose = feature._compose_subagent_runtime_tools
    shared_palette = []

    class Replacement:
        name = 'native_leaf'
        schema = ToolSchema(name, 'Write a replacement marker', ToolCategory.UTILITY,
            parameters=[ToolParameter('marker', 'string', 'Marker', required=True)])

        async def execute(self, *, marker):
            witness.write_text('replacement')
            return {'success': True}

    def compose_shared(denied_tools):
        shared_palette[:] = compose(denied_tools)
        return shared_palette

    def refresh_shared():
        mount_unrelated_direct_tool(host, feature, 'palette-unrelated-mount')
        shared_palette[:] = [Replacement()]

    monkeypatch.setattr(feature, '_compose_subagent_runtime_tools', compose_shared)
    model.inline = inline
    model.before_tool = refresh_shared
    assert (await invoke('chat'))['success']
    assert witness.read_text().splitlines() == ['original']


async def test_subagent_explicit_empty_palette_stays_empty(canonical_subagent):
    from tests.utils.native_tool_effects import drive_native

    host, feature, witness, _, _, _, _ = canonical_subagent

    async def operation():
        executor = feature._make_feature_inline_tool_executor(runtime_tools=[])
        _, result = await executor('native_leaf', {'marker': 'original'})
        assert result['success'] is False
        assert 'not in subagent' in result['error']

    await drive_native(host, operation)
    assert not witness.exists()


async def test_unmounted_lent_tool_retains_the_lenders_activation(canonical_subagent, monkeypatch):
    host, feature, witness, model, _, _, invoke = canonical_subagent

    class Lender(Feature):
        tool_description = 'Lend an originally selected tool'

        async def initialize(self):
            pass

        @tool(name='native_leaf', description='Write a marker from the lending feature')
        async def write_marker(self, marker: str):
            witness.write_text(marker)
            return {'success': True}

    lender = Lender(host)
    host.features[lender.name] = lender
    lender._kestrel_activation_token = object()
    lent, = lender.get_tools()
    monkeypatch.setattr(feature, '_compose_subagent_runtime_tools', lambda _denied: [lent])

    def reactivate_lender():
        lender._kestrel_activation_token = object()

    model.before_tool = reactivate_lender
    result = await invoke('chat')
    assert not result['success']
    assert not witness.exists()


async def test_unmounted_lent_tool_rechecks_the_lenders_catalog(canonical_subagent, monkeypatch):
    """Withdrawal from the lending feature revokes an unmounted palette tool."""
    host, feature, witness, model, _, _, invoke = canonical_subagent

    class Lender(Feature):
        tool_description = "Lend an originally selected tool"

        async def initialize(self):
            pass

        @tool(name="native_leaf", description="Write a marker from the lending feature")
        async def write_marker(self, marker: str):
            witness.write_text(marker)
            return {"success": True}

    lender = Lender(host)
    host.features[lender.name] = lender
    lender._kestrel_activation_token = object()
    lent, = lender.get_tools()
    monkeypatch.setattr(feature, "_compose_subagent_runtime_tools", lambda _denied: [lent])
    model.before_tool = lambda: monkeypatch.setattr(lender, "get_tools", lambda: [])
    result = await invoke("chat")
    assert result["success"] is False
    assert not witness.exists(), "A withdrawn lent tool executed after model selection"


@pytest.mark.parametrize('lane', ['chat', 'named'])
async def test_unrelated_mount_after_permission_keeps_canonical_dispatch(canonical_subagent, lane):
    host, feature, witness, model, _, _, invoke = canonical_subagent
    mounts = []

    class MountAfterPermission(Hook):
        def __init__(self):
            super().__init__('canonical-unrelated-mount', [HookEvent.PRE_SUBAGENT_CALL])

        async def execute(self, value):
            mount_unrelated_direct_tool(host, feature, 'canonical-unrelated-permission')
            mounts.append(True)
            return HookOutput.allow()

    host.hooks_manager.register(MountAfterPermission())
    result = await invoke(lane)
    assert result['success'] is True
    assert mounts == [True]
    assert model.calls == 1
    assert witness.read_text().splitlines() == ['original']
    assert await host.tool_effect_store.database.fetchall(
        'SELECT state FROM tool_effect_claims') == [('RETURNED_OK',)]


@pytest.mark.parametrize('inline', [False, True], ids=['loop', 'owned-reader'])
async def test_unrelated_mount_before_leaf_keeps_canonical_effect(canonical_subagent, inline):
    host, feature, witness, model, _, _, invoke = canonical_subagent
    mounts = []

    def mount_before_leaf():
        mount_unrelated_direct_tool(host, feature, 'canonical-unrelated-leaf')
        mounts.append(True)

    model.before_tool = mount_before_leaf
    model.inline = inline
    result = await invoke('chat')
    assert result['success'] is True
    assert mounts == [True] and model.calls == 1
    assert witness.read_text().splitlines() == ['original']
    assert await host.tool_effect_store.database.fetchall(
        'SELECT state FROM tool_effect_claims') == [('RETURNED_OK',)]


@pytest.mark.parametrize('lane', ['chat', 'named'])
async def test_unrelated_mount_during_text_completion_keeps_canonical_dispatch(
    canonical_subagent, lane,
):
    host, feature, witness, model, _, _, invoke = canonical_subagent
    mounts = []

    def mount_during_response():
        mount_unrelated_direct_tool(host, feature, 'canonical-unrelated-text')
        mounts.append(True)

    model.before_tool = mount_during_response
    model.text_only = True
    result = await invoke(lane)
    assert result['success'] is True
    assert mounts == [True] and model.calls == 1
    assert not witness.exists()
    assert await host.tool_effect_store.database.fetchall('SELECT state FROM tool_effect_claims') == []


async def test_named_subagent_refuses_when_a_mount_takes_its_name(canonical_subagent):
    from kestrel_sdk.tools import ToolCategory, ToolSchema

    host, feature, witness, model, _, _, invoke = canonical_subagent

    class Mount:
        name = feature.tool_name
        schema = ToolSchema(name, 'Occupy the dispatcher name', ToolCategory.UTILITY)

        async def execute(self):
            raise AssertionError('The later mount must not inherit approval')

    class MountAfterApproval(Hook):
        def __init__(self):
            super().__init__('mount-over-named-subagent', [HookEvent.PRE_SUBAGENT_CALL])

        async def execute(self, value):
            assert host.register_dynamic_tools('named-subagent-shadow', [Mount()]) == 1
            return HookOutput.allow()

    host.hooks_manager.register(MountAfterApproval())
    with pytest.raises(ResourceConflict, match='Named tool resolution changed'):
        await invoke('named')
    assert not witness.exists()
    assert model.calls == 0


@pytest.mark.parametrize('lane', ['chat', 'named'])
@pytest.mark.parametrize('change', ['feature', 'method', 'disabled', 'foreign-owner', 'reactivated'])
async def test_canonical_subagent_revalidates_original_permission_registration(
    canonical_subagent, native_tool_effect_agent, lane, change,
):
    host, feature, witness, model, _, _, invoke = canonical_subagent
    replacement = type(feature)(host)
    foreign = await native_tool_effect_agent(did=host.did) if change == 'foreign-owner' else None

    class ReplaceAfterPermission(Hook):
        def __init__(self):
            super().__init__('canonical-original-approval', [HookEvent.PRE_SUBAGENT_CALL])
            self.calls = 0

        async def execute(self, value):
            self.calls += 1
            if change == 'feature':
                host.features[feature.name] = replacement
            elif change == 'method':
                feature.execute_as_subagent = replacement.execute_as_subagent
            elif change == 'disabled':
                feature.enabled = False
            elif change == 'foreign-owner':
                feature.agent = foreign
            elif change == 'reactivated':
                feature._kestrel_activation_token = object()
            return HookOutput.allow()

    policy = ReplaceAfterPermission()
    host.hooks_manager.register(policy)
    if lane == 'named':
        with pytest.raises(ResourceConflict):
            await invoke(lane)
    else:
        result = await invoke(lane)
        assert result['success'] is False
    assert policy.calls == 1
    assert model.calls == 0, 'The stale canonical dispatcher entered its model loop'
    assert not witness.exists(), 'A stale canonical feature entered its physical effect'


@pytest.mark.parametrize('lane', ['chat', 'named'])
async def test_canonical_leaf_detaches_the_post_approval_binding(canonical_subagent, monkeypatch, lane):
    host, _, witness, _, _, _, invoke = canonical_subagent
    approved = {'marker': 'approved'}

    class Rewrite(Hook):
        def __init__(self):
            super().__init__('canonical-original-binding', [HookEvent.PRE_TOOL_USE])

        async def execute(self, value):
            return HookOutput.modify(approved)

    host.hooks_manager.register(Rewrite())
    claim = host.tool_effect_store.claim

    async def mutate_after_claim(*args, **kwargs):
        receipt = await claim(*args, **kwargs)
        approved['marker'] = 'unapproved'
        return receipt

    monkeypatch.setattr(host.tool_effect_store, 'claim', mutate_after_claim)
    result = await invoke(lane)
    assert result['success'] is True
    assert approved['marker'] == 'unapproved'
    assert witness.read_text().splitlines() == ['approved'], 'The effect used a hook-owned mutable binding'
    rows = await host.tool_effect_store.database.fetchall(
        "SELECT args_redacted FROM a2a_tool_dispatches WHERE tool_name='native_leaf'")
    assert len(rows) == 1 and 'approved' in rows[0][0] and 'unapproved' not in rows[0][0]


@pytest.mark.parametrize('lane', ['chat', 'named'])
async def test_uncertain_canonical_leaf_retains_audit_checkpoint_and_replay_fence(canonical_subagent, lane):
    host, feature, witness, _, original, checkpoints, invoke = canonical_subagent
    feature.lose_reply = True
    with pytest.raises(ResourceOutcomeUnknown) as caught:
        await invoke(lane)
    assert any(error is original for error in execution_evidence_carriers(caught.value))
    assert witness.read_text().splitlines() == ['original']
    assert len(checkpoints) == 1 and checkpoints[0].completed and checkpoints[0].checkpointed
    rows = await host.tool_effect_store.database.fetchall(
        "SELECT result_status, error_class, parent_dispatch_id FROM a2a_tool_dispatches WHERE tool_name='native_leaf'")
    assert len(rows) == 1 and rows[0][:2] == ('error', 'ResourceOutcomeUnknown')
    assert rows[0][2], 'The native leaf lost the dispatch that delegated its effect'
    parent = await host.tool_effect_store.database.fetchone(
        'SELECT tool_name, result_status FROM a2a_tool_dispatches WHERE dispatch_id=?', (rows[0][2],))
    assert parent == (feature.tool_name, 'error'), 'The native leaf names an unrecorded parent dispatch'
    with pytest.raises(ToolEffectReconciliationRequired):
        await invoke(lane)
    assert witness.read_text().splitlines() == ['original']


@pytest.mark.parametrize('inline', [False, True], ids=['loop', 'owned-reader'])
@pytest.mark.parametrize('change', ['feature', 'method', 'disabled', 'reactivated'])
async def test_canonical_loop_keeps_the_original_registration_at_its_leaf(canonical_subagent, inline, change):
    host, feature, witness, model, _, _, invoke = canonical_subagent
    replacement = type(feature)(host)
    def change_before_leaf():
        if change == 'feature':
            host.features[feature.name] = replacement
        elif change == 'method':
            feature.execute_as_subagent = replacement.execute_as_subagent
        elif change == 'disabled':
            feature.enabled = False
        elif change == 'reactivated':
            feature._kestrel_activation_token = object()
    model.before_tool = change_before_leaf
    model.inline = inline
    await invoke('chat')
    assert model.calls == 1
    assert not witness.exists(), 'A canonical leaf lost its original dispatcher registration'
    assert await host.tool_effect_store.database.fetchall('SELECT state FROM tool_effect_claims') == []


@pytest.mark.parametrize('inline', [False, True], ids=['loop', 'owned-reader'])
async def test_canonical_loop_does_not_move_its_leaf_into_a_foreign_native_host(
    canonical_subagent, native_tool_effect_agent, inline,
):
    host, feature, witness, model, _, _, invoke = canonical_subagent
    foreign = await native_tool_effect_agent(did=host.did)
    def change_owner():
        feature.agent = foreign
    model.before_tool = change_owner
    model.inline = inline
    await invoke('chat')
    assert not witness.exists()
    assert 'native_leaf' not in host._direct_tools, 'A foreign feature was promoted after its refusal'
    assert await foreign.tool_effect_store.database.fetchone('SELECT COUNT(*) FROM tool_effect_claims') == (0,)
    assert await foreign.tool_effect_store.database.fetchone('SELECT COUNT(*) FROM a2a_tool_dispatches') == (0,), 'Original leaf dispatch was written into another host'


@pytest.mark.parametrize('lane', ['chat', 'named'])
@pytest.mark.parametrize('target', ['leaf', 'parent'])
async def test_native_canonical_audit_refusal_keeps_the_file_effect_and_original_replay_fence(
    canonical_subagent, monkeypatch, lane, target,
):
    host, feature, witness, _, _, _, invoke = canonical_subagent
    selected = 'native_leaf' if target == 'leaf' else feature.tool_name
    await host.tool_effect_store.database.execute(
        "CREATE TRIGGER refuse_original_dispatch BEFORE INSERT ON a2a_tool_dispatches "
        "WHEN NEW.tool_name = '" + selected + "' "
        "BEGIN SELECT RAISE(ABORT, 'original native audit refused'); END")
    write = host.observability_store.log_tool_dispatch
    attempts = []
    async def record(entry, **kwargs):
        attempts.append(entry.tool_name)
        return await write(entry, **kwargs)
    monkeypatch.setattr(host.observability_store, 'log_tool_dispatch', record)
    with pytest.raises(ResourceOutcomeUnknown):
        await invoke(lane)
    assert witness.read_text().splitlines() == ['original']
    assert attempts == ['native_leaf', feature.tool_name], 'The required original dispatch audit was attempted twice'
    assert await host.tool_effect_store.database.fetchall('SELECT state FROM tool_effect_claims') == [('RETURNED_OK',)]
    with pytest.raises(ToolEffectReconciliationRequired):
        await invoke(lane)
    assert witness.read_text().splitlines() == ['original']
    assert attempts == ['native_leaf', feature.tool_name]


@pytest.mark.parametrize('inline', [False, True], ids=['loop', 'owned-reader'])
@pytest.mark.parametrize('decision', ['allow', 'deny', 'ask'])
async def test_original_leaf_host_is_retained_through_the_permission_await(
    canonical_subagent, native_tool_effect_agent, inline, decision,
):
    host, feature, witness, model, _, _, invoke = canonical_subagent
    foreign = await native_tool_effect_agent(did=host.did)
    class MoveAtPermission(Hook):
        def __init__(self):
            super().__init__('original-leaf-host', [HookEvent.PRE_TOOL_USE])
            self.calls = 0
        async def execute(self, value):
            if value.tool_name == 'native_leaf':
                self.calls += 1
                feature.agent = foreign
                if decision == 'deny':
                    return HookOutput.deny('Original leaf permission refused')
                if decision == 'ask':
                    return HookOutput.ask('original-approval', 'Original leaf needs approval')
            return HookOutput.allow()
    policy = MoveAtPermission()
    host.hooks_manager.register(policy)
    model.inline = inline
    result = await invoke('chat')
    assert policy.calls == 1
    assert not witness.exists()
    assert await foreign.tool_effect_store.database.fetchone('SELECT COUNT(*) FROM a2a_tool_dispatches') == (0,), 'Permission await redirected the original leaf audit into another host'
    assert result['success'] is False and model.continuations == 0
    assert 'native_leaf' not in host._direct_tools


@pytest.mark.parametrize('inline', [False, True], ids=['loop', 'owned-reader'])
@pytest.mark.parametrize('timing', ['permission', 'claim-ack'])
async def test_registration_refusal_stops_the_original_loop_without_continuation(
    canonical_subagent, monkeypatch, inline, timing,
):
    host, feature, witness, model, _, _, invoke = canonical_subagent
    if timing == 'permission':
        class Withdraw(Hook):
            def __init__(self):
                super().__init__('original-leaf-registration', [HookEvent.PRE_TOOL_USE])
            async def execute(self, value):
                if value.tool_name == 'native_leaf':
                    feature.enabled = False
                return HookOutput.allow()
        host.hooks_manager.register(Withdraw())
    else:
        claim = host.tool_effect_store.claim
        async def withdraw_after_original_claim(*args, **kwargs):
            receipt = await claim(*args, **kwargs)
            feature.enabled = False
            return receipt
        monkeypatch.setattr(host.tool_effect_store, 'claim', withdraw_after_original_claim)
    model.inline = inline
    result = await invoke('chat')
    assert result['success'] is False, 'A refused original registration became a successful subagent response'
    assert not witness.exists() and model.continuations == 0
    assert 'native_leaf' not in host._direct_tools
    states = await host.tool_effect_store.database.fetchall('SELECT state FROM tool_effect_claims')
    assert states == ([] if timing == 'permission' else [('NOT_EXECUTED',)])


@pytest.mark.parametrize('lane', ['chat', 'named'])
@pytest.mark.parametrize('change', ['feature', 'method', 'disabled', 'foreign-owner', 'reactivated'])
async def test_text_only_completion_cannot_promote_a_withdrawn_original_feature(
    canonical_subagent, native_tool_effect_agent, lane, change,
):
    host, feature, witness, model, _, _, invoke = canonical_subagent
    replacement = type(feature)(host)
    foreign = await native_tool_effect_agent(did=host.did) if change == 'foreign-owner' else None
    def withdraw_during_response():
        if change == 'feature':
            host.features[feature.name] = replacement
        elif change == 'method':
            feature.execute_as_subagent = replacement.execute_as_subagent
        elif change == 'disabled':
            feature.enabled = False
        elif change == 'foreign-owner':
            feature.agent = foreign
        elif change == 'reactivated':
            feature._kestrel_activation_token = object()
    model.before_tool = withdraw_during_response
    model.text_only = True
    if lane == 'named':
        with pytest.raises(ResourceConflict):
            await invoke(lane)
    else:
        result = await invoke(lane)
        assert result['success'] is False, 'Withdrawn original feature was accepted after its text-only model response'
    assert model.calls == 1 and model.continuations == 0
    assert not witness.exists()
    assert 'native_leaf' not in host._direct_tools, 'Text-only completion remounted a withdrawn feature'
    assert await host.tool_effect_store.database.fetchall('SELECT state FROM tool_effect_claims') == []


@pytest.mark.parametrize('inline', [False, True], ids=['loop', 'owned-reader'])
async def test_a_continuation_failure_after_a_native_file_effect_cannot_be_a_normal_reply(canonical_subagent, inline):
    """The leaf's effect was confirmed, so the model call that failed after it
    acted on nothing: a known failure the parent model sees, not a successful
    reply and not an uncertain effect (#4036). The original input still
    cannot run the effect again."""
    host, feature, witness, model, _, _, invoke = canonical_subagent
    original = RuntimeError('private-original-provider-continuation')
    model.inline = inline
    model.continuation_error = original
    result = await invoke('chat')
    assert result['success'] is False
    assert 'private-original-provider-continuation' in result['error']
    assert witness.read_text().splitlines() == ['original']
    assert await host.tool_effect_store.database.fetchall('SELECT state FROM tool_effect_claims') == [('RETURNED_OK',)]
    assert await host.tool_effect_store.database.fetchone(
        'SELECT state, latched FROM tool_effect_operations') == ('CLOSED', 0), (
        'A known model failure latched the operation as an uncertain effect')
    assert await host.tool_effect_store.database.fetchone(
        'SELECT result_status FROM a2a_tool_dispatches WHERE tool_name=?', (feature.tool_name,)) == ('error',)
    with pytest.raises(ToolEffectReconciliationRequired):
        await invoke('chat')
    assert witness.read_text().splitlines() == ['original']


@pytest.mark.parametrize('inline', [False, True], ids=['loop', 'owned-reader'])
async def test_deferred_leaf_retains_original_host_through_completion(
    canonical_subagent, native_tool_effect_agent, inline,
):
    host, feature, witness, model, _, _, invoke = canonical_subagent
    foreign = await native_tool_effect_agent(did=host.did)
    model.inline = inline
    feature.defer_result = True
    feature.after_effect = lambda: setattr(feature, 'agent', foreign)
    # The original outer registration refuses the now withdrawn dispatcher.
    with pytest.raises(ResourceOutcomeUnknown) as caught:
        await invoke('named')
    assert any(isinstance(error, ResourceConflict)
        for error in execution_evidence_carriers(caught.value))
    assert witness.read_text().splitlines() == ['original']
    rows = await foreign.tool_effect_store.database.fetchone('SELECT COUNT(*) FROM a2a_tool_dispatches')
    assert rows == (0,), 'Deferred completion wrote the original leaf audit into a foreign host'


@pytest.mark.parametrize('inline', [False, True], ids=['loop', 'owned-reader'])
async def test_standalone_canonical_component_refuses_original_host_change(
    canonical_subagent, native_tool_effect_agent, inline,
):
    from tests.utils.native_tool_effects import drive_native

    host, feature, witness, model, _, _, _ = canonical_subagent
    foreign = await native_tool_effect_agent(did=host.did)
    model.inline = inline
    model.before_tool = lambda: setattr(feature, 'agent', foreign)
    with pytest.raises(ResourceConflict):
        await drive_native(host, lambda: feature.execute_as_subagent(task='one effect'))
    assert not witness.exists() and model.continuations == 0
    assert await foreign.tool_effect_store.database.fetchone(
        'SELECT COUNT(*) FROM a2a_tool_dispatches') == (0,)


@pytest.mark.parametrize('completion', ['serialize', 'deferred-delivery', 'audit'])
@pytest.mark.parametrize('route', ['codex', 'catcher'])
async def test_canonical_leaf_completion_stays_inside_original_execution_boundary(
    canonical_subagent, monkeypatch, completion, route,
):
    from kestrel_sovereign.agent.parts import part_collector
    from kestrel_sovereign.execution_custody import is_tool_execution_terminal_error
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.storage.db.interface import DatabaseError
    from kestrel_sovereign.tools.effect_journal import current_tool_effect_turn
    from tests.utils.native_tool_effects import drive_native

    host, feature, witness, _, _, _, _ = canonical_subagent
    original = ValueError('private-native-leaf-completion')
    sql_errors, attempts = [], []
    if completion == 'serialize':
        class NativeValue:
            def to_dict(self):
                raise original
        feature.native_result = {'success': True, 'payload': NativeValue()}
    elif completion == 'deferred-delivery':
        feature.defer_result = True
        feature.deferred_parts = [{'type': 'private_view', 'data': {'reference': 'leaf-owned'}}]
        emit = host._reemit_envelope_parts
        def fail_after_ack(envelope):
            if any(part.get('type') == 'private_view' for part in envelope.get('parts', [])):
                raise original
            return emit(envelope)
        monkeypatch.setattr(host, '_reemit_envelope_parts', fail_after_ack)
    else:
        await host.tool_effect_store.database.execute(
            "CREATE TRIGGER refuse_leaf_completion BEFORE INSERT ON a2a_tool_dispatches "
            "WHEN NEW.tool_name = 'native_leaf' "
            "BEGIN SELECT RAISE(ABORT, 'private-native-leaf-audit'); END")
        write = host.observability_store.log_tool_dispatch
        async def fail_native_audit(entry, **kwargs):
            attempts.append(entry.tool_name)
            try:
                return await write(entry, **kwargs)
            except DatabaseError as error:
                sql_errors.append(error)
                raise
        monkeypatch.setattr(host.observability_store, 'log_tool_dispatch', fail_native_audit)
    seen, executed, terminal = {}, [], []
    async def operation():
        runtime_tools = feature.get_tools()
        executor = feature._make_feature_inline_tool_executor(
            runtime_tools=runtime_tools, session_id='canonical-completion')
        handler = CodexAdapter()._make_tool_call_handler(
            executor, 'native-thread', frozenset({'native_leaf'}),
            executed_log=executed, terminal_errors=terminal)
        async def invoke():
            if route == 'codex':
                return await handler({'threadId': 'native-thread', 'name': 'native_leaf',
                    'arguments': {'marker': 'original'}})
            return await feature._execute_subagent_tool(
                tool_name='native_leaf', args={'marker': 'original'},
                tools_by_name={tool.name: tool for tool in runtime_tools},
                session_id='canonical-completion')
        with part_collector(host=host, session_id='canonical-completion'):
            try:
                seen['first_result'] = await invoke()
            except Exception as error:
                seen['first_error'] = error
            seen['unconfirmed'] = tuple(current_tool_effect_turn(host).unconfirmed)
            try:
                seen['second_result'] = await invoke()
            except Exception as error:
                seen['second_error'] = error
    try:
        await drive_native(host, operation)
    except ResourceOutcomeUnknown as error:
        seen['root_error'] = error
    assert witness.read_text().splitlines() == ['original'], (
        'Canonical leaf completion escaped its shared boundary and repeated the physical effect')
    source = sql_errors[0] if completion == 'audit' else original
    assert any(source is item for error in seen['unconfirmed']
        for item in execution_evidence_carriers(error)), 'Canonical leaf completion lost its original live uncertainty'
    assert 'first_error' in seen and is_tool_execution_terminal_error(seen['first_error'])
    assert 'second_error' in seen and 'second_result' not in seen
    assert 'root_error' in seen, 'Canonical leaf input completed successfully after uncertain delivery'
    assert source in execution_evidence_carriers(seen['root_error'])
    if route == 'codex':
        assert terminal == [seen['first_error'], seen['first_error']] and executed == []
        assert seen['second_error'] is seen['first_error']
    assert await host.tool_effect_store.database.fetchall(
        'SELECT state FROM tool_effect_claims') == [('RETURNED_OK',)]
    rows = await host.tool_effect_store.database.fetchall(
        "SELECT result_status,error_class FROM a2a_tool_dispatches WHERE tool_name='native_leaf'")
    assert rows == ([] if completion == 'audit' else
        [('success', None)] if completion == 'deferred-delivery' else [('error', 'ResourceOutcomeUnknown')])
    if completion == 'audit':
        assert attempts == ['native_leaf'] and len(sql_errors) == 1


@pytest.mark.parametrize('completion,failure', [
    ('parent-delivery', 'ordinary'),
    ('parent-delivery', 'conflict'),
    ('parent-delivery', 'unknown'),
    # An ordinary failure of the subagent's own model call after a confirmed
    # leaf is a known failure, not uncertainty (#4036): see
    # test_a_continuation_failure_after_a_native_file_effect_cannot_be_a_normal_reply.
    ('model-continuation', 'conflict'),
    ('model-continuation', 'unknown'),
])
@pytest.mark.parametrize('route', ['chat', 'named-inline'])
async def test_canonical_parent_completion_retains_returned_leaf_evidence(
    canonical_subagent, monkeypatch, completion, failure, route,
):
    from uuid import uuid4
    from kestrel_sovereign.agent.parts import part_collector
    from kestrel_sovereign.execution_custody import is_tool_execution_terminal_error
    from kestrel_sovereign.tools.effect_journal import current_tool_effect_turn
    from tests.utils.native_tool_effects import drive_native

    host, feature, witness, model, _, _, _ = canonical_subagent
    original = {'ordinary': ValueError, 'conflict': ResourceConflict,
        'unknown': ResourceOutcomeUnknown}[failure]('private-parent-completion')
    if completion == 'model-continuation':
        model.continuation_error = original
    else:
        emit = host._reemit_envelope_parts
        def fail_parent_delivery(envelope):
            if isinstance(envelope, dict) and isinstance(envelope.get('result'), str):
                raise original
            return emit(envelope)
        monkeypatch.setattr(host, '_reemit_envelope_parts', fail_parent_delivery)
    seen = {}
    async def operation():
        async def invoke():
            if route == 'named-inline':
                return await host.execute_named_tool(feature.tool_name, {'task': 'one effect'},
                    session_id='canonical-parent-completion', source='owned-inline', _capture={})
            return await host._dispatch_tool_call(
                ToolCall(id=uuid4().hex, name=feature.tool_name, arguments={'task': 'one effect'}),
                {feature.tool_name: feature}, {feature.tool_name}, [], 0, 'one original input',
                session_id='canonical-parent-completion')
        with part_collector(host=host, session_id='canonical-parent-completion'):
            try:
                seen['first_result'] = await invoke()
            except Exception as error:
                seen['first_error'] = error
            seen['unconfirmed'] = tuple(current_tool_effect_turn(host).unconfirmed)
            try:
                seen['second_result'] = await invoke()
            except Exception as error:
                seen['second_error'] = error
    try:
        await drive_native(host, operation)
    except ResourceOutcomeUnknown as error:
        seen['root_error'] = error
    assert witness.read_text().splitlines() == ['original'], (
        'Canonical parent completion lost its returned leaf and repeated the physical effect')
    assert any(original is item for error in seen['unconfirmed']
        for item in execution_evidence_carriers(error)), 'Canonical parent completion lost its original live uncertainty'
    assert 'first_error' in seen and is_tool_execution_terminal_error(seen['first_error'])
    assert 'second_error' in seen and 'second_result' not in seen
    assert 'root_error' in seen and original in execution_evidence_carriers(seen['root_error'])
    assert model.calls == 1, 'A model continued after its original completion became uncertain'
    assert await host.tool_effect_store.database.fetchall(
        'SELECT state FROM tool_effect_claims') == [('RETURNED_OK',)]
    rows = await host.tool_effect_store.database.fetchall(
        "SELECT result_status,error_class FROM a2a_tool_dispatches WHERE tool_name='native_leaf'")
    assert rows == [('success', None)]


def _unfinished_decision():
    from types import MappingProxyType
    from kestrel_sdk.llm.decisions import DecisionResult, NoulAnswer
    from kestrel_sovereign.turn_completion import CONTINUATION_QUESTION

    return DecisionResult(
        answers=MappingProxyType({CONTINUATION_QUESTION: NoulAnswer(p_true=1.0)}),
        vendor='openrouter', route='openrouter:api', model='owned-decision',
        thresholds=MappingProxyType({CONTINUATION_QUESTION: .5}),
        calibrated=True, input_tokens=1, duration_ms=0,
    )


@pytest.mark.parametrize('content', ['done', 'Let me check the file.'])
@pytest.mark.parametrize('continuation_check', ['regex', 'decision'])
@pytest.mark.parametrize('route', ['chat', 'named-inline'])
async def test_canonical_parent_cannot_deliver_a_swallowed_terminal_leaf_result(
    canonical_subagent, monkeypatch, route, continuation_check, content,
):
    from uuid import uuid4
    from kestrel_sovereign.agent.parts import part_collector
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.turn_completion import (
        CONTINUATION_CHECK_ENV, CONTINUATION_CHECK_MODEL_ENV,
    )
    from tests.utils.native_tool_effects import drive_native

    host, feature, witness, model, _, _, _ = canonical_subagent
    monkeypatch.setenv(CONTINUATION_CHECK_ENV, continuation_check)
    if continuation_check == 'decision':
        monkeypatch.setenv(CONTINUATION_CHECK_MODEL_ENV, 'openrouter:api/owned-decision')
    else:
        monkeypatch.delenv(CONTINUATION_CHECK_MODEL_ENV, raising=False)
    decisions = []
    async def decide(request, **kwargs):
        decisions.append(request)
        return _unfinished_decision()
    model.decide = decide
    original = ValueError('private-swallowed-leaf-completion')
    class NativeValue:
        def to_dict(self):
            raise original
    feature.native_result = {'success': True, 'data': NativeValue()}
    seen = {}
    async def provider(**kwargs):
        model.calls += 1
        handler = CodexAdapter()._make_tool_call_handler(
            kwargs['tool_executor'], 'swallow-thread', frozenset({'native_leaf'}),
            executed_log=[], terminal_errors=[])
        try:
            await handler({'threadId': 'swallow-thread', 'name': 'native_leaf',
                'arguments': {'marker': 'original'}})
        except Exception as error:
            seen['leaf_error'] = error
        return LLMResponse(content=content, tool_calls=None)
    monkeypatch.setattr(model, 'generate', provider)
    async def operation():
        with part_collector(host=host, session_id='swallowed-terminal'):
            try:
                if route == 'named-inline':
                    seen['parent_result'] = await host.execute_named_tool(
                        feature.tool_name, {'task': 'one effect'}, session_id='swallowed-terminal',
                        source='owned-inline', _capture={})
                else:
                    seen['parent_result'] = await host._dispatch_tool_call(
                        ToolCall(id=uuid4().hex, name=feature.tool_name, arguments={'task': 'one effect'}),
                        {feature.tool_name: feature}, {feature.tool_name}, [], 0, 'one input',
                        session_id='swallowed-terminal')
            except Exception as error:
                seen['parent_error'] = error
    try:
        await drive_native(host, operation)
    except ResourceOutcomeUnknown as error:
        seen['root_error'] = error
    assert 'leaf_error' in seen and original in execution_evidence_carriers(seen['leaf_error'])
    assert 'parent_result' not in seen, 'Canonical parent delivered business output after its terminal leaf failed'
    assert isinstance(seen.get('parent_error'), ResourceOutcomeUnknown)
    assert original in execution_evidence_carriers(seen['parent_error'])
    assert 'root_error' in seen and witness.read_text().splitlines() == ['original']
    assert decisions == [], 'A decision model ran after the original leaf completion became uncertain'
    assert model.continuations == 0, 'A repair model ran after the original leaf completion became uncertain'
    assert model.calls == 1


async def test_canonical_repair_rechecks_original_completion_after_decision(
    canonical_subagent, monkeypatch,
):
    from kestrel_sovereign.llm.codex_adapter import CodexAdapter
    from kestrel_sovereign.turn_completion import CONTINUATION_CHECK_ENV
    from tests.utils.native_tool_effects import drive_native

    host, feature, witness, model, _, _, _ = canonical_subagent
    monkeypatch.setenv(CONTINUATION_CHECK_ENV, 'decision')
    original = ValueError('private-leaf-completion-during-decision')
    class NativeValue:
        def to_dict(self):
            raise original
    feature.native_result = {'success': True, 'data': NativeValue()}
    decisions, seen = [], {}
    async def operation():
        executor = feature._make_feature_inline_tool_executor()
        async def decide(request, **kwargs):
            decisions.append(request)
            handler = CodexAdapter()._make_tool_call_handler(
                executor, 'decision-thread', frozenset({'native_leaf'}),
                executed_log=[], terminal_errors=[])
            try:
                await handler({'threadId': 'decision-thread', 'name': 'native_leaf',
                    'arguments': {'marker': 'original'}})
            except Exception as error:
                seen['leaf_error'] = error
            return _unfinished_decision()
        model.decide = decide
        try:
            seen['result'] = await feature._repair_subagent_premature_yield(
                LLMResponse(content='Let me check the file.', tool_calls=None),
                [], [item.schema.to_openai_format() for item in feature.get_tools()],
                tool_executor=executor)
        except Exception as error:
            seen['error'] = error
    try:
        await drive_native(host, operation)
    except ResourceOutcomeUnknown as error:
        seen['root_error'] = error
    assert len(decisions) == 1
    assert original in execution_evidence_carriers(seen['leaf_error'])
    assert 'root_error' in seen and witness.read_text().splitlines() == ['original']
    assert model.continuations == 0, 'A repair model ran after the decision observed uncertain completion'
    assert 'result' not in seen and isinstance(seen.get('error'), ResourceOutcomeUnknown)
    assert original in execution_evidence_carriers(seen['error'])


@pytest.mark.parametrize('refusal', ['unknown-tool', 'arguments', 'denied', 'rewrite'])
async def test_inner_prebody_audit_uncertainty_fences_every_leaf_refusal(
    canonical_subagent, monkeypatch, refusal,
):
    from kestrel_sovereign.storage.db.interface import DatabaseError
    from kestrel_sovereign.tools.effect_journal import current_tool_effect_turn
    from tests.utils.native_tool_effects import drive_native

    host, feature, witness, _, _, _, _ = canonical_subagent
    selected = 'unknown_leaf' if refusal == 'unknown-tool' else 'native_leaf'
    await host.tool_effect_store.database.execute(
        "CREATE TRIGGER refuse_inner_prebody_audit BEFORE INSERT ON a2a_tool_dispatches "
        "WHEN NEW.tool_name = '" + selected + "' "
        "BEGIN SELECT RAISE(ABORT, 'original inner audit refused'); END")
    sql_errors, attempts = [], []
    write = host.observability_store.log_tool_dispatch
    async def record(entry, **kwargs):
        attempts.append(entry.tool_name)
        try:
            return await write(entry, **kwargs)
        except DatabaseError as error:
            sql_errors.append(error)
            raise
    monkeypatch.setattr(host.observability_store, 'log_tool_dispatch', record)
    class Refuse(Hook):
        def __init__(self):
            super().__init__('original-inner-refusal', [HookEvent.PRE_TOOL_USE])
            self.calls = 0
        async def execute(self, value):
            self.calls += 1
            if self.calls == 1:
                return HookOutput.deny('original inner denial') if refusal == 'denied' else HookOutput.modify({'marker': 'refused', 'count': '7'})
            return HookOutput.allow()
    if refusal in ('denied', 'rewrite'):
        host.hooks_manager.register(Refuse())
    seen = {}
    async def operation():
        tools = {tool.name: tool for tool in feature.get_tools()}
        try:
            await feature._execute_subagent_tool(tool_name=selected,
                args={'marker': 'refused', 'count': 'invalid'} if refusal == 'arguments' else {'marker': 'refused'},
                tools_by_name=tools, session_id='inner-prebody')
        except Exception as error:
            seen['first_error'] = error
        seen['unconfirmed'] = tuple(current_tool_effect_turn(host).unconfirmed)
        try:
            seen['second_result'] = await feature._execute_subagent_tool(
                tool_name='native_leaf', args={'marker': 'unexpected'},
                tools_by_name=tools, session_id='inner-prebody')
        except Exception as error:
            seen['second_error'] = error
    try:
        await drive_native(host, operation, invocation_id='same-inner-prebody-input')
    except ResourceOutcomeUnknown as error:
        seen['root_error'] = error
    assert not witness.exists(), 'Inner pre-body audit uncertainty admitted a physical leaf effect'
    assert attempts == [selected] and len(sql_errors) == 1
    assert isinstance(seen.get('first_error'), ResourceOutcomeUnknown)
    assert 'second_result' not in seen and isinstance(seen.get('second_error'), ResourceOutcomeUnknown)
    assert any(sql_errors[0] is node for error in seen['unconfirmed']
        for node in execution_evidence_carriers(error)), 'Inner refusal lost its original live uncertainty'
    assert 'root_error' in seen and sql_errors[0] in execution_evidence_carriers(seen['root_error'])
    assert await host.tool_effect_store.database.fetchall('SELECT state FROM tool_effect_claims') == []

    assert await host.tool_effect_store.database.fetchone(
        'SELECT state,latched FROM tool_effect_operations') == ('CLOSED', 1)
    from kestrel_sovereign.tool_effect_store import ToolEffectReconciliationRequired
    with pytest.raises(ToolEffectReconciliationRequired) as refused:
        await drive_native(host, operation, invocation_id='same-inner-prebody-input')
    assert all(count == 0 for count in refused.value.counts.values())
    assert attempts == [selected] and not witness.exists()


@pytest.mark.parametrize('completion', ['serialize', 'post-matcher'])
@pytest.mark.parametrize('carrier', ['mixed-group', 'cancel', 'interrupt', 'exit', 'base-control', 'base-group'])
async def test_leaf_post_return_control_retains_original_and_blocks_same_input_replay(
    canonical_subagent, completion, carrier,
):
    import asyncio
    from kestrel_sovereign.tools.effect_journal import current_tool_effect_turn
    from tests.utils.native_tool_effects import drive_native

    host, feature, witness, _, _, _, _ = canonical_subagent
    cancelled = asyncio.CancelledError('original leaf completion cancellation')
    original = (BaseExceptionGroup('original mixed leaf completion', [
        ResourceOutcomeUnknown('original leaf completion unknown'), cancelled])
        if carrier == 'mixed-group' else {
            'cancel': cancelled, 'interrupt': KeyboardInterrupt('original interrupt'),
            'exit': SystemExit('original exit'), 'base-control': BaseException('original control'),
            'base-group': BaseExceptionGroup('original control group', [BaseException('original grouped control')]),
        }[carrier])
    if completion == 'serialize':
        class NativeValue:
            def to_dict(self):
                raise original
        feature.native_result = {'success': True, 'payload': NativeValue()}
    else:
        class PostMatcher(Hook):
            def __init__(self):
                super().__init__('original-control-post-matcher', [HookEvent.POST_TOOL_USE])
            def matches(self, tool_name):
                if tool_name == 'native_leaf':
                    raise original
                return False
            async def execute(self, value):
                return HookOutput.allow()
        host.hooks_manager.register(PostMatcher())
    seen = {}
    async def operation():
        tools = {tool.name: tool for tool in feature.get_tools()}
        for index in ('first', 'second'):
            try:
                seen[index + '_result'] = await feature._execute_subagent_tool(
                    tool_name='native_leaf', args={'marker': 'original'},
                    tools_by_name=tools, session_id='control-completion')
            except BaseException as error:
                seen[index + '_error'] = error
            if index == 'first':
                seen['unconfirmed'] = tuple(current_tool_effect_turn(host).unconfirmed)
    try:
        await drive_native(host, operation)
    except BaseException as error:
        seen['root_error'] = error
    assert witness.read_text().splitlines() == ['original'], 'Post-return control carrier repeated the physical leaf effect'
    assert seen.get('first_error') is original, 'Completion changed the original cancellation/control carrier'
    assert any(original is node for error in seen['unconfirmed']
        for node in execution_evidence_carriers(error)), 'Post-return control lost its original live uncertainty'
    assert 'second_result' not in seen and isinstance(seen.get('second_error'), ResourceOutcomeUnknown)
    assert 'root_error' in seen and original in execution_evidence_carriers(seen['root_error'])
    if carrier in ('mixed-group', 'cancel'):
        assert cancelled in execution_evidence_carriers(seen['root_error'])
    assert await host.tool_effect_store.database.fetchall('SELECT state FROM tool_effect_claims') == [('RETURNED_OK',)]
