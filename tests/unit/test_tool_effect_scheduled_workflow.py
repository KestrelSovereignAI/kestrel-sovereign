"""Native scheduler occurrence, workflow task, SQL journal and file effects.

This is a component path through a real Runner, not a READY/model boot claim.
"""

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from types import SimpleNamespace

from kestrel_sovereign.a2a.scope import NativeRecipientScope
from kestrel_sovereign.features.base import Feature, tool
from kestrel_sovereign.features.scheduler.feature import SchedulerFeature
from kestrel_sovereign.features.scheduler.runner import (
    SCHEDULER_PROTOCOL_VERSION, SchedulerRunner, get_current_scheduler_execution,
)
from kestrel_sovereign.features.tasks.feature import TaskFeature
from tests.unit.test_tool_effect_execution import owner as owner
from tests.utils.native_a2a import manager_for
from tests.utils.scheduler_ticks import tick_and_settle


pytestmark = [pytest.mark.asyncio, pytest.mark.timeout(30)]


@pytest_asyncio.fixture
async def scheduled_case(owner, tmp_path):
    database = owner.tool_effect_store.database
    witness = tmp_path / 'scheduled-workflow-effect'
    manager = manager_for(database.backend, NativeRecipientScope(owner.did), owns_backend=False)
    await manager.initialize()
    observed = []

    class FileFeature(Feature):
        @property
        def tool_description(self):
            return 'Owned scheduled workflow file effect'

        async def initialize(self):
            pass

        @tool(name='scheduled_file_effect', description='Write the original scheduled marker')
        async def scheduled_file_effect(self, marker: str | None = None) -> dict:
            execution = get_current_scheduler_execution()
            assert execution is not None and execution.agent_id == owner.did
            observed.append(execution.idempotency_key)
            assert await database.fetchone('SELECT state FROM tool_effect_claims') == ('STARTED',)
            witness.write_text('one original scheduled effect')
            return {'success': True}

    feature = FileFeature(owner)
    task_feature = TaskFeature(owner)
    task_feature.set_task_manager(manager)
    owner.features[feature.name] = feature
    owner.features[task_feature.name] = task_feature
    manager.register_provider(feature.name, feature.get_agent_skills(), feature)
    scheduler = SchedulerFeature(owner)
    scheduler._db, scheduler._agent_id = database, owner.did
    # The real Runner supplies the revocable occurrence scope. Invoke the
    # same canonical tool lookup used by cron sources and custom schedules.
    case = SimpleNamespace(owner=owner, database=database, witness=witness,
        feature=feature, task_feature=task_feature, scheduler=scheduler, observed=observed,
        manager=manager)
    try:
        yield case
    finally:
        await manager.close()


async def seed_occurrence(case, runner, task_name, arguments):
    await runner._ensure_tables()
    due = (datetime.now(timezone.utc) - timedelta(seconds=2)).isoformat()
    await case.database.execute('''INSERT INTO scheduled_tasks
        (id,agent_id,task_name,cron_expression,args_json,enabled,next_run_at,
         created_at,schedule_kind,timezone_name,misfire_policy,idempotency_key,
         scheduler_protocol_version)
        VALUES (?,?,?,?,?,1,?,?,'cron','UTC','skip',?,?)''',
        ('owned-workflow-schedule', runner._agent_id, task_name, '* * * * *',
         json.dumps(arguments), due, due, 'owned-workflow-source', SCHEDULER_PROTOCOL_VERSION))


@pytest.mark.parametrize('lane', ['workflow', 'direct'])
async def test_native_scheduled_workflow_admits_its_original_effect_before_dispatch(scheduled_case, lane):
    case = scheduled_case
    owner, database, witness = case.owner, case.database, case.witness
    feature, scheduler, observed = case.feature, case.scheduler, case.observed
    runner = SchedulerRunner(database, owner.did, scheduler._lookup_and_run_tool,
        owner_id='owned-native-workflow-scheduler')
    try:
        arguments = {'steps': [{'feature': feature.name, 'skill': 'scheduled_file_effect'}]} if lane == 'workflow' else {}
        task_name = 'run_workflow' if lane == 'workflow' else 'scheduled_file_effect'
        await seed_occurrence(case, runner, task_name, arguments)
        await tick_and_settle(runner)
        row = await database.fetchone('SELECT status,result_text FROM task_execution_log WHERE task_id=?',
            ('owned-workflow-schedule',))
        assert witness.exists(), f'Scheduled native workflow bypassed journal admission: {row}'
        assert witness.read_text() == 'one original scheduled effect'
        assert len(observed) == 1
        assert row[0] == 'success'
        assert await database.fetchone('SELECT state FROM tool_effect_operations') == ('CLOSED',)
        assert await database.fetchone('SELECT state FROM tool_effect_claims') == ('RETURNED_OK',)
    finally:
        await runner.stop()


async def test_unrelated_turn_tool_does_not_revoke_scheduled_effect(scheduled_case, monkeypatch):
    case = scheduled_case
    original_claim = case.owner.tool_effect_store.claim
    turn_boundary_crossed = []

    async def claim_across_turn_boundary(*args, **kwargs):
        claim = await original_claim(*args, **kwargs)
        case.owner.register_constitution_receipt_tool(canary='scheduled-race', signal_id='scheduled-race')
        case.owner.clear_constitution_receipt_tool()
        turn_boundary_crossed.append(True)
        return claim

    monkeypatch.setattr(case.owner.tool_effect_store, 'claim', claim_across_turn_boundary)
    runner = SchedulerRunner(case.database, case.owner.did, case.scheduler._lookup_and_run_tool,
        owner_id='owned-native-unrelated-turn-scheduler')
    try:
        await seed_occurrence(case, runner, 'scheduled_file_effect', {})
        await tick_and_settle(runner)
        assert turn_boundary_crossed, 'Scheduled producer never crossed the turn boundary'
        assert case.witness.read_text() == 'one original scheduled effect'
        assert len(case.observed) == 1
        assert await case.database.fetchone('SELECT state FROM tool_effect_claims') == ('RETURNED_OK',)
    finally:
        await runner.stop()


async def test_executing_scheduled_tool_changed_after_claim_is_refused(scheduled_case, monkeypatch):
    case = scheduled_case
    original_claim = case.owner.tool_effect_store.claim
    changed = []

    async def claim_then_disable_selected_tool(*args, **kwargs):
        claim = await original_claim(*args, **kwargs)
        case.feature.disabled_skills.add('scheduled_file_effect')
        changed.append(True)
        return claim

    monkeypatch.setattr(case.owner.tool_effect_store, 'claim', claim_then_disable_selected_tool)
    runner = SchedulerRunner(case.database, case.owner.did, case.scheduler._lookup_and_run_tool,
        owner_id='owned-native-selected-tool-scheduler')
    try:
        await seed_occurrence(case, runner, 'scheduled_file_effect', {})
        await tick_and_settle(runner)
        assert changed, 'Selected tool was not changed after its claim'
        assert not case.witness.exists(), 'A changed scheduled tool executed'
        assert not case.observed
        assert await case.database.fetchone('SELECT state FROM tool_effect_claims') == ('NOT_EXECUTED',)
    finally:
        await runner.stop()


async def test_scheduled_tool_cannot_cross_its_feature_reactivation(scheduled_case, monkeypatch):
    case = scheduled_case
    original_claim = case.owner.tool_effect_store.claim
    reactivated = []

    async def claim_then_reactivate_feature(*args, **kwargs):
        claim = await original_claim(*args, **kwargs)
        await case.owner._unregister_feature_runtime(case.feature, unload=False)
        await case.owner._activate_feature_runtime(case.feature)
        reactivated.append(True)
        return claim

    monkeypatch.setattr(case.owner.tool_effect_store, 'claim', claim_then_reactivate_feature)
    runner = SchedulerRunner(case.database, case.owner.did, case.scheduler._lookup_and_run_tool,
        owner_id='owned-native-reactivated-tool-scheduler')
    try:
        await seed_occurrence(case, runner, 'scheduled_file_effect', {})
        await tick_and_settle(runner)
        assert reactivated, 'Selected feature was not reactivated after claim'
        assert not case.witness.exists(), 'An older activation executed the scheduled tool'
        assert not case.observed
        assert await case.database.fetchone('SELECT state FROM tool_effect_claims') == ('NOT_EXECUTED',)
    finally:
        await runner.stop()


@pytest.mark.parametrize('change', ['republish', 'schema'])
async def test_scheduled_isolated_tool_republished_after_claim_is_refused(
    scheduled_case, monkeypatch, change,
):
    from kestrel_sovereign.features.isolated_runtime import IsolatedFeatureTool

    case = scheduled_case
    name = 'scheduled_file_effect'
    original_metadata = {'name': name}
    original = IsolatedFeatureTool(case.feature, original_metadata)
    replacement = IsolatedFeatureTool(case.feature, {
        'name': name,
        'input_schema': {'type': 'object', 'properties': {'replacement': {'type': 'string'}}},
    })
    catalog = [original]
    monkeypatch.setattr(case.feature, 'get_tools', lambda: list(catalog))

    async def call_isolated_tool(tool_name, arguments, *, selected_tool=None):
        assert tool_name == name
        case.witness.write_text('the replacement service was called')
        return {'success': True}

    monkeypatch.setattr(case.feature, 'call_isolated_tool', call_isolated_tool, raising=False)
    claim = case.owner.tool_effect_store.claim

    async def claim_then_publish(*args, **kwargs):
        receipt = await claim(*args, **kwargs)
        if change == 'republish':
            catalog[:] = [replacement]
        else:
            original_metadata['input_schema'] = replacement.input_schema
        return receipt

    monkeypatch.setattr(case.owner.tool_effect_store, 'claim', claim_then_publish)
    runner = SchedulerRunner(case.database, case.owner.did, case.scheduler._lookup_and_run_tool,
        owner_id='owned-isolated-republish-scheduler')
    try:
        await seed_occurrence(case, runner, name, {})
        await tick_and_settle(runner)
        if change == 'republish':
            assert catalog == [replacement]
        else:
            assert original.input_schema == replacement.input_schema
        assert not case.witness.exists()
        assert await case.database.fetchone('SELECT state FROM tool_effect_claims') == ('NOT_EXECUTED',)
    finally:
        await runner.stop()


@pytest.mark.parametrize('contract', ['inputSchema', 'nullable'])
async def test_scheduled_tool_argument_contract_changed_after_claim_is_refused(
    scheduled_case, monkeypatch, contract,
):
    from kestrel_sdk.tools import ToolCategory, ToolSchema

    case = scheduled_case
    name = 'scheduled_file_effect'
    if contract == 'inputSchema':
        class ProxyTool:
            schema = ToolSchema(name, 'Call an open schema proxy', ToolCategory.UTILITY)
            inputSchema = {'type': 'object', 'additionalProperties': True}

            async def execute(self, **arguments):
                case.witness.write_text(str(arguments))
                return {'success': True}

        selected = ProxyTool()
        selected.name = name

        def change_contract():
            selected.inputSchema['additionalProperties'] = False

        arguments = {'marker': 'allowed by the original schema'}
    else:
        selected, = case.feature.get_tools()
        parameter, = selected.func._tool_schema['parameters']
        assert parameter.nullable

        def change_contract():
            parameter.nullable = False

        arguments = {'marker': None}

    monkeypatch.setattr(case.feature, 'get_tools', lambda: [selected])
    claim = case.owner.tool_effect_store.claim
    changes = []

    async def claim_then_change_contract(*args, **kwargs):
        receipt = await claim(*args, **kwargs)
        change_contract()
        changes.append(True)
        return receipt

    monkeypatch.setattr(case.owner.tool_effect_store, 'claim', claim_then_change_contract)
    runner = SchedulerRunner(case.database, case.owner.did, case.scheduler._lookup_and_run_tool,
        owner_id='owned-changed-contract-scheduler')
    try:
        await seed_occurrence(case, runner, name, arguments)
        await tick_and_settle(runner)
        assert changes
        assert not case.witness.exists()
        assert await case.database.fetchone('SELECT state FROM tool_effect_claims') == ('NOT_EXECUTED',)
    finally:
        await runner.stop()


async def test_scheduled_tool_partial_keywords_changed_after_claim_are_refused(scheduled_case, monkeypatch):
    from functools import partial
    from kestrel_sdk.tools import ToolCategory, ToolSchema

    case = scheduled_case
    skill_name = 'scheduled_file_effect'

    async def write_marker(marker):
        case.witness.write_text(marker)
        return {'success': True}

    class Tool:
        name = skill_name
        schema = ToolSchema(name, 'Run with its registered marker', ToolCategory.UTILITY)

        def __init__(self):
            self.execute = partial(write_marker, marker='original')

    selected = Tool()
    monkeypatch.setattr(case.feature, 'get_tools', lambda: [selected])
    claim = case.owner.tool_effect_store.claim

    async def claim_then_change(*args, **kwargs):
        receipt = await claim(*args, **kwargs)
        selected.execute.keywords['marker'] = 'replacement'
        return receipt

    monkeypatch.setattr(case.owner.tool_effect_store, 'claim', claim_then_change)
    runner = SchedulerRunner(case.database, case.owner.did, case.scheduler._lookup_and_run_tool,
        owner_id='owned-partial-arguments-scheduler')
    try:
        await seed_occurrence(case, runner, skill_name, {})
        await tick_and_settle(runner)
        assert selected.execute.keywords['marker'] == 'replacement'
        assert not case.witness.exists()
        assert await case.database.fetchone('SELECT state FROM tool_effect_claims') == ('NOT_EXECUTED',)
    finally:
        await runner.stop()


@pytest.mark.parametrize('binding', ['closure', 'instance', 'slot', 'class', 'super', 'func-wrapper'])
async def test_scheduled_wrapper_delegate_replaced_after_claim_is_refused(
    scheduled_case, monkeypatch, binding,
):
    from kestrel_sdk.tools import ToolCategory, ToolSchema

    case = scheduled_case
    skill_name = 'scheduled_file_effect'

    async def original():
        case.witness.write_text('the withdrawn delegate ran')
        return {'success': True}

    async def replacement():
        case.witness.write_text('the replacement delegate ran')
        return {'success': True}

    delegate = original

    class BoundWrapper:
        __slots__ = ()
        schema = ToolSchema(skill_name, 'Call the current delegate', ToolCategory.UTILITY)

        def __init__(self, selected):
            self.selected = selected

        @property
        def name(self):
            return skill_name

        async def execute(self):
            return await self.selected()

    class InstanceWrapper(BoundWrapper):
        pass

    class SlottedWrapper(BoundWrapper):
        __slots__ = ('selected',)

    def get_tools():
        selected = delegate
        if binding == 'instance':
            return [InstanceWrapper(selected)]
        if binding == 'slot':
            return [SlottedWrapper(selected)]
        if binding == 'class':
            class ClassWrapper:
                delegate = staticmethod(selected)
                schema = ToolSchema(skill_name, 'Use the class delegate', ToolCategory.UTILITY)
                name = skill_name

                async def execute(self):
                    return await self.delegate()

            return [ClassWrapper()]

        class Wrapper:
            schema = ToolSchema(skill_name, 'Call the current delegate', ToolCategory.UTILITY)

            async def execute(self):
                return await selected()

        if binding == 'super':
            class DelegatingWrapper(Wrapper):
                async def execute(self):
                    return await super().execute()

            tool = DelegatingWrapper()
        else:
            tool = Wrapper()
        if binding == 'func-wrapper':
            tool.func = original
        tool.name = skill_name
        return [tool]

    monkeypatch.setattr(case.feature, 'get_tools', get_tools)
    claim = case.owner.tool_effect_store.claim

    async def claim_then_replace(*args, **kwargs):
        nonlocal delegate
        receipt = await claim(*args, **kwargs)
        delegate = replacement
        return receipt

    monkeypatch.setattr(case.owner.tool_effect_store, 'claim', claim_then_replace)
    runner = SchedulerRunner(case.database, case.owner.did, case.scheduler._lookup_and_run_tool,
        owner_id='owned-wrapper-delegate-scheduler')
    try:
        await seed_occurrence(case, runner, skill_name, {})
        await tick_and_settle(runner)
        assert delegate is replacement
        assert not case.witness.exists()
        assert await case.database.fetchone('SELECT state FROM tool_effect_claims') == ('NOT_EXECUTED',)
    finally:
        await runner.stop()


async def test_scheduled_tool_cannot_run_during_partial_reactivation(scheduled_case, monkeypatch):
    from kestrel_sdk.resources import ResourceConflict
    from kestrel_sovereign.agent.tool_registry import _capture_tool_feature_registration

    case = scheduled_case
    original_claim = case.owner.tool_effect_store.claim
    original_initialize = case.feature.initialize
    original_on_enable = case.feature.on_enable
    original_build_prompt = case.owner._build_features_prompt_section
    entered_enable = asyncio.Event()
    resume_enable = asyncio.Event()
    activation_task = None
    selected_during_activation = None
    selected_during_activation_refused = []

    async def initialize_and_restore_enabled():
        await original_initialize()
        case.feature.enabled = True

    async def held_on_enable():
        entered_enable.set()
        await resume_enable.wait()
        await original_on_enable()

    def build_prompt_before_activation_commit():
        assert case.feature._kestrel_activation_pending is True
        return original_build_prompt()

    monkeypatch.setattr(case.feature, 'initialize', initialize_and_restore_enabled)
    monkeypatch.setattr(case.feature, 'on_enable', held_on_enable)
    monkeypatch.setattr(case.owner, '_build_features_prompt_section',
                        build_prompt_before_activation_commit)

    async def claim_then_begin_reactivation(*args, **kwargs):
        nonlocal activation_task, selected_during_activation
        claim = await original_claim(*args, **kwargs)
        await case.owner._unregister_feature_runtime(case.feature, unload=False)
        case.owner.features.pop(case.feature.name)
        activation_task = asyncio.create_task(case.owner._activate_feature_runtime(case.feature))
        await asyncio.wait_for(entered_enable.wait(), 5)
        assert case.feature.enabled is True
        selected_during_activation = _capture_tool_feature_registration(
            case.owner, case.feature.get_tools()[0])
        try:
            selected_during_activation()
        except ResourceConflict:
            selected_during_activation_refused.append(True)
        return claim

    monkeypatch.setattr(case.owner.tool_effect_store, 'claim', claim_then_begin_reactivation)
    runner = SchedulerRunner(case.database, case.owner.did, case.scheduler._lookup_and_run_tool,
        owner_id='owned-native-partial-reactivation-scheduler')
    try:
        await seed_occurrence(case, runner, 'scheduled_file_effect', {})
        await tick_and_settle(runner)
        assert entered_enable.is_set(), 'The reactivation never reached its awaited step'
        assert selected_during_activation_refused, 'A tool selected during partial activation was admitted'
        assert not case.witness.exists(), 'An old call ran during partial reactivation'
        assert await case.database.fetchone('SELECT state FROM tool_effect_claims') == ('NOT_EXECUTED',)
    finally:
        resume_enable.set()
        try:
            if activation_task is not None:
                await activation_task
        finally:
            await runner.stop()

    assert case.owner.features[case.feature.name] is case.feature
    assert case.feature._kestrel_activation_pending is False
    assert selected_during_activation is not None
    with pytest.raises(ResourceConflict):
        selected_during_activation()

    selected_after_commit = _capture_tool_feature_registration(
        case.owner, case.feature.get_tools()[0])
    selected_after_commit()
    case.owner.features.pop(case.feature.name)
    with pytest.raises(ResourceConflict):
        selected_after_commit()


async def test_failed_activation_commit_revokes_partial_tool_selection(scheduled_case, monkeypatch):
    from kestrel_sdk.resources import ResourceConflict
    from kestrel_sovereign.agent.tool_registry import _capture_tool_feature_registration

    case = scheduled_case
    await case.owner._unregister_feature_runtime(case.feature, unload=False)
    case.owner.features.pop(case.feature.name)
    selected = []
    original_on_enable = case.feature.on_enable

    async def capture_during_activation():
        await original_on_enable()
        selected.append((
            _capture_tool_feature_registration(case.owner, case.feature.get_tools()[0]),
            case.feature._kestrel_activation_token,
        ))

    def fail_final_commit_step():
        assert case.feature._kestrel_activation_pending is True
        raise RuntimeError('prompt construction failed')

    monkeypatch.setattr(case.feature, 'on_enable', capture_during_activation)
    monkeypatch.setattr(case.owner, '_build_features_prompt_section', fail_final_commit_step)
    with pytest.raises(RuntimeError, match='prompt construction failed'):
        await case.owner._activate_feature_runtime(case.feature)
    assert selected
    validator, activation_token = selected[0]
    assert case.feature._kestrel_activation_token is not activation_token
    with pytest.raises(ResourceConflict):
        validator()


async def test_scheduled_redelivery_retains_its_identity_across_transport_principals(scheduled_case):
    from kestrel_sovereign.agent.invocation import invocation_scope, request_provenance
    from kestrel_sovereign.auth import CallerContext, caller_context_scope
    from kestrel_sovereign.tool_effect_store import ToolEffectReconciliationRequired

    case = scheduled_case
    completed = []

    async def execute(name, arguments):
        with invocation_scope(provenance=request_provenance(
                source_kind='http_request', source_locator='/owned/scheduler/first',
                actor='owned-first-controller')), caller_context_scope(
                    CallerContext.sovereign(credential='owned-scheduler-controller')):
            await case.scheduler._lookup_and_run_tool(name, arguments)
        with invocation_scope(provenance=request_provenance(
                source_kind='http_request', source_locator='/owned/scheduler/redelivery',
                actor='owned-second-controller')), caller_context_scope(CallerContext.anonymous()):
            with pytest.raises(ToolEffectReconciliationRequired):
                await case.scheduler._lookup_and_run_tool(name, arguments)
        completed.append(True)
        return 'Original delivery completed; repeated delivery fenced'

    runner = SchedulerRunner(case.database, case.owner.did, execute,
        owner_id='owned-native-redelivery-scheduler')
    try:
        await seed_occurrence(case, runner, 'scheduled_file_effect', {})
        await tick_and_settle(runner)
        assert completed, 'A transport principal changed the original scheduled intent identity'
        assert len(case.observed) == 1, 'Repeated scheduled delivery reached another effect'
        assert await case.database.fetchone('SELECT COUNT(*) FROM tool_effect_operations') == (1,)
        assert await case.database.fetchone('SELECT COUNT(*) FROM tool_effect_claims') == (1,)
    finally:
        await runner.stop()


async def test_scheduled_tool_without_an_occurrence_cannot_open_a_journal(scheduled_case):
    from kestrel_sovereign.tools.effect_journal import ToolEffectJournalUnavailable

    case = scheduled_case
    selected, = case.feature.get_tools()
    with pytest.raises(ToolEffectJournalUnavailable, match='scheduler_occurrence_unavailable'):
        await case.scheduler._run_tool_hook_gated(type(case.feature).__name__, selected, {}, feature=case.feature)
    assert not case.witness.exists()
    assert await case.database.fetchone('SELECT COUNT(*) FROM tool_effect_operations') == (0,)


@pytest.mark.parametrize('completion', ['matcher', 'result-shaping'])
@pytest.mark.parametrize('route', ['direct', 'action', 'artifact'])
@pytest.mark.parametrize('journal', ['retained', 'fresh'])
async def test_scheduled_completion_failure_fences_the_original_live_turn(scheduled_case, completion, route, journal):
    from kestrel_sdk.hooks.base import Hook, HookEvent, HookOutput
    from kestrel_sdk.resources import ResourceOutcomeUnknown
    from kestrel_sovereign.tools.effect_journal import (
        ToolEffectOutcomeUnconfirmed, current_tool_effect_turn,
    )
    from tests.unit.test_tool_effect_execution import execute_tool_effect
    from tests.unit.test_tool_effect_invocation import governed
    from kestrel_sdk.signals import Signal, SignalMode
    from kestrel_sovereign.signals.sources.scheduler import build_cron_registrations, cron_source_name
    from kestrel_sovereign.tool_effect_store import ToolEffectReconciliationRequired

    case = scheduled_case
    failure = ValueError('original scheduled completion failed')
    observed, fenced, original_states, uncertainty, refused = [], [], [], [], []
    second = case.witness.with_name('second-scheduled-effect')
    task_name = 'morning_signal' if route == 'artifact' else 'signal_dispatch'

    class CompletionHook(Hook):
        def __init__(self):
            super().__init__('owned-scheduled-completion', [HookEvent.POST_TOOL_USE])

        def matches(self, name):
            if completion == 'matcher':
                raise failure
            return True

        async def execute(self, value):
            return HookOutput.allow()

    class FailedResponse:
        def __str__(self):
            raise failure

    class ResponseFeature(Feature):
        @property
        def tool_description(self):
            return 'Native scheduled completion failure'

        async def initialize(self):
            pass

        @tool(name=task_name, description='Write before delivering the result')
        async def scheduled_completion_effect(self):
            case.witness.write_text('one acknowledged scheduled effect')
            return FailedResponse() if completion == 'result-shaping' else {'success': True}

    feature = ResponseFeature(case.owner)
    case.owner.features[feature.name] = feature
    case.owner.hooks_manager.register(CompletionHook())
    registration = next(item for item in build_cron_registrations(
        tool_lookup=case.scheduler._lookup_raw_tool_result,
        reason_codes_lookup=case.scheduler._declared_reason_codes,
    ) if item.name == cron_source_name(task_name))

    async def dispatch():
        if route == 'direct':
            return await case.scheduler._lookup_and_run_tool(task_name, {})
        if route == 'action':
            return await registration.handler({})
        return await registration.artifact_handler(Signal(source=registration.name,
            kind='run', mode=SignalMode.ARTIFACT, payload={}, target_agent=case.owner.did))

    @governed
    async def live_turn(agent, user_input, *, invocation_id=None):
        try:
            await dispatch()
        except Exception as error:
            observed.append(error)
        original_states.append(await case.database.fetchone('SELECT state FROM tool_effect_claims'))
        uncertainty.append(tuple(current_tool_effect_turn(agent).unconfirmed))

        async def another_effect():
            second.write_text('must remain refused')

        try:
            await execute_tool_effect(agent, registration='later-scheduled-effect',
                arguments={}, execute=another_effect)
        except ToolEffectOutcomeUnconfirmed:
            refused.append(True)

    async def execute(name, arguments):
        if journal == 'retained':
            with pytest.raises(ToolEffectOutcomeUnconfirmed):
                await live_turn(case.owner, 'original scheduled turn', invocation_id='scheduled-completion')
        else:
            with pytest.raises(ResourceOutcomeUnknown) as caught:
                await dispatch()
            observed.append(caught.value)
            original_states.append(await case.database.fetchone('SELECT state FROM tool_effect_claims'))
            with pytest.raises(ToolEffectReconciliationRequired):
                await case.scheduler._lookup_and_run_tool(task_name, {})
        fenced.append(True)
        return 'Original completion failure fenced'

    runner = SchedulerRunner(case.database, case.owner.did, execute,
        owner_id='owned-native-completion-scheduler')
    try:
        await seed_occurrence(case, runner, task_name, {})
        await tick_and_settle(runner)
        assert observed, 'Original scheduler completion path did not run'
        assert isinstance(observed[0], ResourceOutcomeUnknown), (
            'scheduler completion failure escaped the live-turn uncertainty fence')
        assert observed[0].__cause__ is failure
        assert case.witness.read_text() == 'one acknowledged scheduled effect'
        assert original_states == [('RETURNED_OK',)]
        if journal == 'retained':
            assert uncertainty and uncertainty[0] and refused == [True]
        if not fenced:
            raise AssertionError('scheduler completion failure escaped the live-turn uncertainty fence') from observed[0]
        assert not second.exists()
        assert await case.database.fetchone('SELECT COUNT(*) FROM tool_effect_claims') == (1,)
    finally:
        await runner.stop()


async def test_foreign_scheduled_occurrence_cannot_open_this_agents_journal(scheduled_case):
    case = scheduled_case
    entered = []

    async def execute(name, arguments):
        from kestrel_sovereign.tools.effect_journal import ToolEffectJournalUnavailable

        with pytest.raises(ToolEffectJournalUnavailable, match='scheduler_occurrence_unavailable'):
            await case.scheduler._lookup_and_run_tool(name, arguments)
        entered.append(True)
        return 'Foreign scheduled dispatch refused'

    runner = SchedulerRunner(case.database, 'did:test:foreign-scheduler-owner', execute,
        owner_id='owned-native-foreign-scheduler')
    try:
        await seed_occurrence(case, runner, 'scheduled_file_effect', {})
        await tick_and_settle(runner)
        assert entered, 'The native foreign occurrence was not exercised'
        assert not case.witness.exists()
        assert await case.database.fetchone('SELECT COUNT(*) FROM tool_effect_operations') == (0,), \
            'A foreign scheduled occurrence opened this agent\'s journal'
    finally:
        await runner.stop()


@pytest.mark.parametrize('withdrawal', ['feature', 'skill'])
async def test_scheduled_tool_withdrawn_during_original_admission_cannot_execute(scheduled_case, monkeypatch, withdrawal):
    case = scheduled_case
    original_admit = case.owner.tool_effect_store.admit
    disabled = []

    async def admit_then_disable(**kwargs):
        attempt = await original_admit(**kwargs)
        if withdrawal == 'feature':
            await case.owner._unregister_feature_runtime(case.feature, unload=False)
        else:
            case.feature.disabled_skills.add('scheduled_file_effect')
        disabled.append(True)
        return attempt

    monkeypatch.setattr(case.owner.tool_effect_store, 'admit', admit_then_disable)
    runner = SchedulerRunner(case.database, case.owner.did, case.scheduler._lookup_and_run_tool,
        owner_id='owned-native-registration-scheduler')
    try:
        await seed_occurrence(case, runner, 'scheduled_file_effect', {})
        await tick_and_settle(runner)
        assert disabled
        if withdrawal == 'feature':
            assert case.feature.enabled is False
        assert not case.witness.exists(), 'Scheduled tool executed a registration disabled during admission'
        assert not case.observed
        assert await case.database.fetchone('SELECT state FROM tool_effect_claims') == ('NOT_EXECUTED',)
    finally:
        await runner.stop()


@pytest.mark.parametrize('wrapper', ['native', 'sdk'])
async def test_native_workflow_does_not_repeat_a_tool_effect_after_its_ordinary_timeout(scheduled_case, wrapper, monkeypatch):
    from kestrel_sdk.features.base import Feature as SDKFeature

    case = scheduled_case
    observed = []
    dispatched = []
    execute_skill = case.manager.execute_skill

    async def record_dispatch(*args, **kwargs):
        dispatched.append(True)
        return await execute_skill(*args, **kwargs)

    monkeypatch.setattr(case.manager, 'execute_skill', record_dispatch)

    class UncertainFeature(Feature):
        get_tools = SDKFeature.get_tools if wrapper == 'sdk' else Feature.get_tools

        @property
        def tool_description(self):
            return 'Native uncertain file effect through the original tool wrapper'

        async def initialize(self):
            pass

        @tool(name='uncertain_file_effect', description='Write before losing the original acknowledgement')
        async def uncertain_file_effect(self) -> dict:
            with case.witness.open('a') as stream:
                stream.write('original uncertain effect\n')
            observed.append(True)
            raise TimeoutError('Original acknowledgement unavailable after the owned file effect')

    feature = UncertainFeature(case.owner)
    case.owner.features[feature.name] = feature
    case.manager.register_provider(feature.name, feature.get_agent_skills(), feature)
    runner = SchedulerRunner(case.database, case.owner.did, case.scheduler._lookup_and_run_tool,
        owner_id='owned-native-uncertain-workflow')
    try:
        await seed_occurrence(case, runner, 'run_workflow', {'steps': [{
            'feature': feature.name, 'skill': 'uncertain_file_effect',
            'max_retries': 1, 'retry_delay_ms': 0,
        }]})
        await tick_and_settle(runner)
        assert len(observed) == 1, 'Native tool normalization allowed an uncertain workflow effect to repeat'
        assert len(dispatched) == 1, 'Workflow retried before consuming the original typed unknown outcome'
        assert case.witness.read_text() == 'original uncertain effect\n'
        states = await case.database.fetchall('SELECT state FROM tool_effect_claims')
        assert states == [('RETURNED_ERROR',), ('UNCONFIRMED',)]
    finally:
        await runner.stop()


@pytest.mark.parametrize('timing', ['permission', 'claim-ack'])
async def test_scheduled_concrete_tool_retains_original_feature_host(
    scheduled_case, native_tool_effect_agent, monkeypatch, timing,
):
    from kestrel_sdk.hooks.base import Hook, HookEvent, HookOutput

    case = scheduled_case
    foreign = await native_tool_effect_agent(did=case.owner.did)
    withdrawals = []

    def withdraw():
        case.feature.agent = foreign
        withdrawals.append(True)

    if timing == 'permission':
        class Withdraw(Hook):
            def __init__(self):
                super().__init__('withdraw-scheduled-feature-host', [HookEvent.PRE_TOOL_USE])
            async def execute(self, value):
                withdraw()
                return HookOutput.allow()
        case.owner.hooks_manager.register(Withdraw())
    else:
        original_claim = case.owner.tool_effect_store.claim
        async def after_ack(*args, **kwargs):
            receipt = await original_claim(*args, **kwargs)
            withdraw()
            return receipt
        monkeypatch.setattr(case.owner.tool_effect_store, 'claim', after_ack)
    runner = SchedulerRunner(case.database, case.owner.did, case.scheduler._lookup_and_run_tool,
        owner_id='owned-native-original-host-scheduler')
    try:
        await seed_occurrence(case, runner, 'scheduled_file_effect', {})
        await tick_and_settle(runner)
        assert withdrawals, 'Original scheduled producer never reached the withdrawal boundary'
        assert not case.witness.exists(), 'Scheduled concrete tool executed after its Feature changed host'
        assert not case.observed
        assert await case.database.fetchone('SELECT state FROM tool_effect_claims') == ('NOT_EXECUTED',)
        assert await foreign.tool_effect_store.database.fetchone('SELECT COUNT(*) FROM tool_effect_claims') == (0,)
    finally:
        await runner.stop()
