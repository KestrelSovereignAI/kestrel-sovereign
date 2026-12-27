"""Every transport shares typed, content-free effect failure semantics."""

import pytest
import asyncio
from kestrel_sdk.resources import ResourceOutcomeUnknown

from kestrel_sovereign.api_errors import tool_effect_api_error
from kestrel_sovereign.execution_custody import ExecutionAuthorityError, is_execution_control_error, is_tool_execution_terminal_error
from kestrel_sovereign.tool_effect_store import (
    ToolEffectAttemptClosed, ToolEffectAttemptSuperseded,
    ToolEffectOperationConflict, ToolEffectReconciliationRequired,
)
from kestrel_sovereign.tools.effect_failures import tool_effect_failure
from kestrel_sovereign.tools.effect_journal import (
    ToolEffectJournalUnavailable, ToolEffectPrivacyRefused, ToolInputSuspended, tool_input_suspension,
)


@pytest.mark.parametrize('shape', ['direct', 'cause', 'group'])
def test_input_control_propagates_without_becoming_authority_loss(shape):
    from kestrel_sdk.features.host_errors import is_host_control_error

    signal = ToolInputSuspended(None, [], None)
    if shape == 'cause':
        error = RuntimeError('opaque provider wrapper')
        error.__cause__ = signal
    elif shape == 'group':
        error = ExceptionGroup('original provider control', [signal])
    else:
        error = signal
    assert is_host_control_error(error)
    assert is_tool_execution_terminal_error(error)
    assert not is_execution_control_error(error)
    assert tool_input_suspension(error) is signal


@pytest.mark.parametrize('secondary', [
    ValueError('independent provider failure'), asyncio.CancelledError('caller withdrawal'),
    ResourceOutcomeUnknown('independent native uncertainty'), ExecutionAuthorityError('original admission lost'),
])
def test_input_control_never_overrides_an_independent_terminal(secondary):
    signal = ToolInputSuspended(None, [], None)
    error = BaseExceptionGroup('original independent outcomes', [signal, secondary])
    assert tool_input_suspension(error) is None


@pytest.mark.parametrize('error,code,status,reconcile', [
    (ToolEffectReconciliationRequired({'unsettled': 1}), 'tool_effect_reconciliation_required', 409, True),
    (ToolEffectOperationConflict('private content'), 'tool_effect_operation_conflict', 409, True),
    (ToolEffectAttemptSuperseded('private content'), 'tool_effect_attempt_superseded', 409, True),
    (ToolEffectAttemptClosed('private content'), 'tool_effect_attempt_closed', 409, True),
    (ResourceOutcomeUnknown('private content'), 'tool_effect_outcome_unconfirmed', 502, True),
    (ToolEffectPrivacyRefused('private content'), 'tool_effect_privacy_mode_refused', 403, False),
    (ToolEffectJournalUnavailable('private content'), 'tool_effect_journal_unavailable', 503, False),
])
def test_transport_classification_does_not_reflect_private_failure_content(error, code, status, reconcile):
    failure = tool_effect_failure(error)
    public = tool_effect_api_error(error)
    assert failure.code == public.code == code
    assert failure.status_code == public.status_code == status
    assert failure.reconciliation_required is reconcile
    assert is_tool_execution_terminal_error(error) is reconcile
    assert public.message == failure.message
    assert public.details == failure.details
    assert 'private content' not in public.message
    assert public.headers is None, 'Uncertain effects must not advise automatic HTTP retry'


@pytest.mark.parametrize('kind', ['reconcile', 'conflict', 'superseded', 'closed'])
@pytest.mark.parametrize('shape', ['cause', 'group', 'mixed-group', 'mixed-group-reversed'])
def test_original_reconciliation_classification_survives_finite_delivery_composition(kind, shape):
    original = (ToolEffectReconciliationRequired({'unsettled': 1}) if kind == 'reconcile' else
        {'conflict': ToolEffectOperationConflict, 'superseded': ToolEffectAttemptSuperseded,
         'closed': ToolEffectAttemptClosed}[kind]('private original operation'))
    expected = tool_effect_failure(original)
    if shape == 'cause':
        error = ValueError('private observer diagnostic')
        error.__cause__ = original
    else:
        errors = ([ToolEffectPrivacyRefused('private sibling refusal'), original]
            if shape.startswith('mixed-group') else [original, ValueError('private observer diagnostic')])
        if shape == 'mixed-group-reversed':
            errors.reverse()
        error = ExceptionGroup('actual independent delivery outcomes', errors)
    failure = tool_effect_failure(error)
    assert failure == expected and is_tool_execution_terminal_error(error), (
        'Independent nonterminal failure downgraded original reconciliation disposition')
    assert not is_execution_control_error(error)
    assert 'private' not in tool_effect_api_error(error).message


@pytest.mark.parametrize('error', [ValueError('unrelated failure'), ExecutionAuthorityError('original control')])
def test_unclassified_or_control_errors_are_not_replaced(error):
    assert tool_effect_failure(error) is None
    assert tool_effect_api_error(error) is None


@pytest.mark.parametrize('shape', ['group', 'cause', 'class-hook', 'cause-hook', 'group-hook'])
def test_composite_unknown_has_one_content_free_http_and_sse_failure(shape):
    import json
    from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown
    from kestrel_sovereign.api_errors import tool_effect_api_error
    from kestrel_sovereign.llm.streaming_errors import bridge_sse_error_event
    from kestrel_sovereign.tools.effect_failures import tool_effect_failure

    class OpaqueConflict(ResourceConflict):
        @property
        def __class__(self):
            raise RuntimeError('Application class hook ran during transport classification')
    class OpaqueCause(ResourceConflict):
        @property
        def __cause__(self):
            raise RuntimeError('Application cause hook ran during transport classification')
    class OpaqueGroup(ExceptionGroup):
        @property
        def exceptions(self):
            raise RuntimeError('Application group hook ran during transport classification')

    original = ResourceOutcomeUnknown('PRIVATE_ORIGINAL_EFFECT_MARKER')
    if shape in {'group', 'group-hook'}:
        carrier = (OpaqueGroup if shape == 'group-hook' else ExceptionGroup)(
            'PRIVATE_ENCLOSING_MARKER', [original])
    else:
        carrier = (OpaqueConflict if shape == 'class-hook' else
            OpaqueCause if shape == 'cause-hook' else ResourceConflict)('PRIVATE_ENCLOSING_MARKER')
        BaseException.__cause__.__set__(carrier, original)
    failure = tool_effect_failure(carrier)
    public = tool_effect_api_error(carrier)
    event = bridge_sse_error_event(carrier)
    assert failure is not None and public is not None, 'Explicit unknown outcome lost its typed transport failure'
    assert failure.status_code == public.status_code == 502
    assert failure.code == public.code == 'tool_effect_outcome_unconfirmed'
    assert public.headers is None and failure.reconciliation_required
    assert 'tool_effect_outcome_unconfirmed' in event
    assert 'PRIVATE_' not in json.dumps([failure.message, public.message, event])


def test_transport_unknown_does_not_replace_control_or_borrow_handling_context():
    original = ResourceOutcomeUnknown('Original lost reply')
    control = ExceptionGroup('Original control and unknown', [original, ExecutionAuthorityError('Original authority')])
    assert tool_effect_failure(control) is None
    assert tool_effect_api_error(control) is None
    ordinary = ToolEffectOperationConflict('Original independent conflict')
    ordinary.__context__ = original
    assert tool_effect_failure(ordinary).code == 'tool_effect_operation_conflict'


def test_ordinary_application_class_claim_does_not_run_during_transport_classification():
    class OpaqueFailure(ValueError):
        @property
        def __class__(self):
            raise RuntimeError('Application class hook replaced the ordinary carrier')
    ordinary = OpaqueFailure('Original ordinary failure')
    assert tool_effect_failure(ordinary) is None
    assert tool_effect_api_error(ordinary) is None


def _raised(error, cause=None):
    """``error`` with a real traceback, raised from ``cause`` when given."""
    try:
        raise error from cause
    except BaseException as raised:
        return raised


_RAISE_LINE = _raised(ValueError()).__traceback__.tb_lineno
_ATTEMPT = '0f3c4b2a-9d4e-4c1f-8a7b-2e6d5c4b3a21'
_CLAIM = '7a1b2c3d-4e5f-4a6b-9c8d-0e1f2a3b4c5d'
_SITE_TEXT = (f'phase=claimed_effect attempt={_ATTEMPT} claim={_CLAIM} '
              'claim_state=UNCONFIRMED tool=GitHubFeature/add_github_issue_comment')


def _site(**changes):
    from kestrel_sovereign.tool_effect_errors import ToolEffectUncertaintySite

    fields = dict(phase='claimed_effect', attempt_id=_ATTEMPT, claim_id=_CLAIM,
                  claim_state='UNCONFIRMED', tool='GitHubFeature/add_github_issue_comment')
    fields.update(changes)
    return ToolEffectUncertaintySite(**fields)


def test_described_causes_name_classes_raise_sites_and_journal_ids_only():
    """#4712: the invoke log names which effect and where, never its content."""
    from kestrel_sovereign.tool_effect_errors import ToolEffectOutcomeUnconfirmed
    from kestrel_sovereign.tools.effect_failures import describe_tool_effect_causes

    leaf = _raised(ConnectionError('PRIVATE_body https://api.example.test/PRIVATE_path /Users/PRIVATE'))
    wrapper = ToolEffectOutcomeUnconfirmed('PRIVATE_message')
    wrapper.sites = (_site(),)
    described = describe_tool_effect_causes(_raised(wrapper, leaf))

    assert described == (
        'commit_outcome=none cleanup_debts=0 causes='
        'kestrel_sovereign.tool_effect_errors.ToolEffectOutcomeUnconfirmed'
        f'@tests.unit.test_tool_effect_failures._raised:{_RAISE_LINE}[{_SITE_TEXT}]'
        f' <- builtins.ConnectionError@tests.unit.test_tool_effect_failures._raised:{_RAISE_LINE}'
    )
    assert 'PRIVATE' not in described and __file__ not in described


def test_each_recorded_site_is_named_once_on_its_outermost_carrier():
    """The journal's end of a turn carries every site; its wrapper is not repeated."""
    from kestrel_sovereign.tool_effect_errors import ToolEffectOutcomeUnconfirmed
    from kestrel_sovereign.tools.effect_failures import describe_tool_effect_causes

    claimed, scoped = _site(), _site(phase='native_scope', claim_id=None, claim_state=None, tool=None)
    wrapper = ToolEffectOutcomeUnconfirmed('tool_effect_outcome_unconfirmed')
    wrapper.sites = (claimed,)
    ended = ToolEffectOutcomeUnconfirmed('tool_effect_outcome_unconfirmed')
    ended.sites = (claimed, scoped)
    described = describe_tool_effect_causes(_raised(ended, _raised(wrapper)))

    assert described.count(_SITE_TEXT) == 1
    assert f'[{_SITE_TEXT}; phase=native_scope attempt={_ATTEMPT}] <- ' in described
    assert described.endswith(f'_raised:{_RAISE_LINE}')


def test_described_site_is_revalidated_and_only_read_from_the_journal_type():
    from kestrel_sovereign.tool_effect_errors import ToolEffectOutcomeUnconfirmed
    from kestrel_sovereign.tools.effect_failures import describe_tool_effect_causes

    forged = ToolEffectOutcomeUnconfirmed('tool_effect_outcome_unconfirmed')
    forged.sites = ({'phase': 'PRIVATE_phase', 'attempt_id': 'PRIVATE_attempt'},)
    assert '[' not in describe_tool_effect_causes(forged)
    listed = ToolEffectOutcomeUnconfirmed('tool_effect_outcome_unconfirmed')
    listed.sites = [_site()]
    assert _ATTEMPT not in describe_tool_effect_causes(listed)

    unvetted = ToolEffectOutcomeUnconfirmed('tool_effect_outcome_unconfirmed')
    unvetted.sites = (_site(phase='PRIVATE_phase', attempt_id='PRIVATE_attempt',
        claim_id=_CLAIM.upper(), claim_state='PRIVATE_state', tool='PRIVATE body/x:y/z'),)
    described = describe_tool_effect_causes(unvetted)
    assert described.endswith('@?[phase=? attempt=? claim=? claim_state=? tool=?/?/z]')
    assert 'PRIVATE' not in described

    class HookedStr(str):
        def __hash__(self):
            raise RuntimeError('Application hash hook ran during description')
    hooked = ToolEffectOutcomeUnconfirmed('tool_effect_outcome_unconfirmed')
    hooked.sites = (_site(phase=HookedStr('claimed_effect'), claim_state=HookedStr('UNCONFIRMED'),
        attempt_id=HookedStr(_ATTEMPT), tool=HookedStr('GitHubFeature')),)
    assert describe_tool_effect_causes(hooked).endswith(
        f'[phase=? attempt=? claim={_CLAIM} claim_state=? tool=?]')

    # Neither another outcome-unknown error nor a subclass is read.
    other = ResourceOutcomeUnknown('tool_effect_outcome_unconfirmed')
    other.sites = (_site(),)
    assert _ATTEMPT not in describe_tool_effect_causes(other)

    class Subclass(ToolEffectOutcomeUnconfirmed):
        pass
    subclassed = Subclass('tool_effect_outcome_unconfirmed')
    subclassed.sites = (_site(),)
    assert _ATTEMPT not in describe_tool_effect_causes(subclassed)


@pytest.mark.parametrize('hook', ['traceback', 'metaclass', 'both'])
def test_description_runs_no_application_hook_on_a_classified_carrier(hook):
    """#4712 review: describing a carrier must not raise where classifying it did not.

    The invoke endpoint logs this description between classifying the 502
    and raising it; a description that raised would replace the 502 with 500.
    """
    from kestrel_sdk.resources import ResourceConflict
    from kestrel_sovereign.tools.effect_failures import describe_tool_effect_causes

    class Meta(type):
        def __getattribute__(cls, name):
            if name in {'__module__', '__qualname__', '__name__'}:
                raise RuntimeError('Application metaclass hook ran during description')
            return super().__getattribute__(name)

    class TracebackHook(ResourceConflict):
        @property
        def __traceback__(self):
            raise RuntimeError('Application traceback hook ran during description')

    kind = {
        'traceback': TracebackHook,
        'metaclass': Meta('MetaHooked', (ResourceConflict,), {}),
        'both': Meta('BothHooked', (TracebackHook,), {}),
    }[hook]
    try:
        raise kind('PRIVATE_ENCLOSING_MARKER') from ResourceOutcomeUnknown('PRIVATE_ORIGINAL_MARKER')
    except ResourceConflict as raised:
        carrier = raised
    if hook != 'metaclass':
        with pytest.raises(RuntimeError, match='traceback hook'):
            carrier.__traceback__
    assert tool_effect_api_error(carrier).code == 'tool_effect_outcome_unconfirmed'

    described = describe_tool_effect_causes(carrier)
    name = {'traceback': 'TracebackHook', 'metaclass': 'MetaHooked', 'both': 'BothHooked'}[hook]
    assert described.startswith(
        'commit_outcome=none cleanup_debts=0 causes=tests.unit.test_tool_effect_failures.')
    assert f'{name}@tests.unit.test_tool_effect_failures.' in described
    assert 'test_description_runs_no_application_hook_on_a_classified_carrier:' in described
    assert described.endswith(' <- kestrel_sdk.resources.ResourceOutcomeUnknown@?')
    assert 'PRIVATE' not in described


@pytest.mark.parametrize('registration,expected', [
    (['feature_subagent', 'github', 'github'], 'feature_subagent/github/github'),
    (['GitHubFeature', 'add_github_issue_comment'], 'GitHubFeature/add_github_issue_comment'),
    # Native action context is never read, whatever it holds.
    (['ComputerUseFeature', 'fs_read', {'native_action': {'path': '/Users/PRIVATE'}}, 'after'],
     'ComputerUseFeature/fs_read'),
    # A DID or anything else that is not an identifier is not printed.
    (['a2a-native-handler', 'did:web:PRIVATE.example', 'summarize'], 'a2a-native-handler/?/summarize'),
    (('scheduler', 'Feature', 'tool', 'extra', 'fifth'), 'scheduler/Feature/tool/extra'),
    ('file', None), ({'PRIVATE': 'x'}, None), ([], None), ([{'PRIVATE': 1}], None),
])
def test_tool_registration_name_names_only_code_identifiers(registration, expected):
    from kestrel_sovereign.tools.effect_failures import tool_registration_name

    assert tool_registration_name(registration) == expected


def test_described_causes_are_bounded_and_carry_native_commit_evidence():
    from kestrel_sovereign.execution_custody import ExecutionCommitOutcomeError
    from kestrel_sovereign.tools.effect_failures import (
        MAX_DESCRIBED_CAUSES, describe_tool_effect_causes,
    )

    error = None
    for index in range(MAX_DESCRIBED_CAUSES + 4):
        error = _raised(ValueError(f'PRIVATE_{index}'), error)
    described = describe_tool_effect_causes(error)
    assert described.count('builtins.ValueError@') == MAX_DESCRIBED_CAUSES
    assert described.endswith(' <- +4 more') and 'PRIVATE' not in described

    committed = _raised(ExecutionCommitOutcomeError('unknown'))
    assert describe_tool_effect_causes(
        _raised(ResourceOutcomeUnknown('PRIVATE_outer'), committed)
    ).startswith('commit_outcome=unknown cleanup_debts=0 causes=')


def test_a_class_or_frame_without_a_name_is_described_as_unknown():
    """#4712 review: a heap class can lack ``__module__``, which classification
    never reads; describing it prints ``?`` instead of raising, so the invoke
    endpoint's description cannot fail where its 502 did not."""
    from kestrel_sovereign.tools.effect_failures import describe_tool_effect_causes

    namespace = {}
    exec("Nameless = type('Nameless', (ResourceOutcomeUnknown,), {})",
         {'ResourceOutcomeUnknown': ResourceOutcomeUnknown}, namespace)
    nameless = namespace['Nameless']
    with pytest.raises(AttributeError):
        type.__dict__['__module__'].__get__(nameless)
    carrier = _raised(nameless('PRIVATE_nameless'))
    assert tool_effect_api_error(carrier).code == 'tool_effect_outcome_unconfirmed'

    described = describe_tool_effect_causes(carrier)
    assert described == ('commit_outcome=none cleanup_debts=0 causes='
                         f'?.Nameless@tests.unit.test_tool_effect_failures._raised:{_RAISE_LINE}')

    # A frame whose globals name no module, raised from compiled-in-place code.
    frame_globals = {'ResourceOutcomeUnknown': ResourceOutcomeUnknown}
    exec("def raise_nameless():\n    raise ResourceOutcomeUnknown('PRIVATE_frame')", frame_globals)
    try:
        frame_globals['raise_nameless']()
    except ResourceOutcomeUnknown as raised:
        frameless = raised
    assert describe_tool_effect_causes(frameless).endswith(
        'kestrel_sdk.resources.ResourceOutcomeUnknown@?.raise_nameless:2')
    assert 'PRIVATE' not in described + describe_tool_effect_causes(frameless)


def test_described_sites_are_bounded_and_the_rest_counted():
    from kestrel_sovereign.tool_effect_errors import ToolEffectOutcomeUnconfirmed
    from kestrel_sovereign.tools.effect_failures import (
        MAX_DESCRIBED_SITES, describe_tool_effect_causes,
    )

    ended = ToolEffectOutcomeUnconfirmed('tool_effect_outcome_unconfirmed')
    ended.sites = tuple(_site() for _ in range(MAX_DESCRIBED_SITES + 3))
    wrapper = ToolEffectOutcomeUnconfirmed('tool_effect_outcome_unconfirmed')
    wrapper.sites = ended.sites[:2] + (_site(phase='native_scope'),)
    described = describe_tool_effect_causes(_raised(ended, _raised(wrapper)))

    assert described.count('phase=claimed_effect') == MAX_DESCRIBED_SITES
    assert f'; +3 more sites] <- ' in described
    # The wrapper's first two sites were already counted on the outer carrier;
    # its new one is past the bound.
    assert described.endswith(f'_raised:{_RAISE_LINE}[+1 more sites]')


def test_sites_and_registration_names_are_read_without_application_hooks():
    """The journal reads carried sites and registration names on its uncertainty
    path, where nothing contains an error, so neither may run a hook (#4712)."""
    from kestrel_sovereign.tool_effect_errors import ToolEffectOutcomeUnconfirmed
    from kestrel_sovereign.tools.effect_failures import (
        carried_uncertainty_sites, tool_registration_name,
    )

    class HookedDict(dict):
        def get(self, *_args):
            raise RuntimeError('Application dict hook ran')

    carrier = ToolEffectOutcomeUnconfirmed('tool_effect_outcome_unconfirmed')
    site = _site()
    carrier.__dict__ = HookedDict(sites=(site,))
    assert carried_uncertainty_sites(carrier) == (site,)

    class HookedMeta(type):
        def __eq__(cls, other):
            raise RuntimeError('Application metaclass equality ran')

        __hash__ = type.__hash__

    class Registration(metaclass=HookedMeta):
        pass

    assert tool_registration_name(Registration()) is None
