"""The journal names where every uncertainty was recorded, wrapped or not (#4712).

A site is recorded whenever the journal records an uncertainty: when it wraps
an ordinary failure, and when it must keep an original terminal error
unwrapped. A wrapper carries its own site; the instance the journal raises to
end the turn carries every site recorded so far. An original terminal is never
decorated, so a turn ending on one is named at the invoke endpoint by its
classes and raise sites only. These run the real journal, store and native
scope on an isolated SQLite store; no external I/O.
"""

import asyncio

import pytest
import pytest_asyncio

from kestrel_sdk.resources import ResourceOutcomeUnknown
from kestrel_sovereign._async_ownership import create_owned_task
from kestrel_sovereign.api_errors import tool_effect_api_error
from kestrel_sovereign.execution_custody import (
    ExecutionCommitOutcomeError, execution_evidence_carriers, is_execution_control_error,
)
from kestrel_sovereign.tool_effect_errors import ToolEffectUncertaintySite
from kestrel_sovereign.tools.effect_failures import describe_tool_effect_causes
from kestrel_sovereign.tools.effect_journal import (
    ToolEffectOutcomeUnconfirmed, admit_tool_effect_turn, bind_tool_effect_turn,
    execute_tool_effect, record_tool_effect_completion_failure,
)
from kestrel_sovereign.testing.fixtures import native_tool_effect_agent as native_tool_effect_agent


pytestmark = [pytest.mark.asyncio, pytest.mark.timeout(30)]

REGISTRATION = ['GitHubFeature', 'add_github_issue_comment']
TOOL = 'GitHubFeature/add_github_issue_comment'


def _static_registration() -> None:
    """The synthetic registration in this suite never changes."""


@pytest_asyncio.fixture
async def owner(native_tool_effect_agent):
    yield await native_tool_effect_agent(did='did:test:uncertainty-sites')


async def _admit(owner, key='sites-op'):
    return await admit_tool_effect_turn(
        owner, namespace=['caller', 'sovereign', 'api_key', 'sites-user'],
        client_key=key, request={'input': 'PRIVATE_input', 'session_id': None},
        invocation_id='sites-invocation',
    )


async def _effect(owner, execute):
    return await execute_tool_effect(owner, registration=REGISTRATION, arguments={'body': 'PRIVATE_arg'},
        execute=execute, validate_registration=_static_registration)


async def _claim_id(owner) -> str:
    (claim_id,), = await owner.tool_effect_store.database.fetchall('SELECT claim_id FROM tool_effect_claims')
    return claim_id


def _ends_502(error) -> bool:
    return tool_effect_api_error(error).code == 'tool_effect_outcome_unconfirmed'


async def test_a_wrapped_failure_carries_its_site_to_the_end_of_the_turn(owner):
    turn = await _admit(owner)

    async def fail():
        raise ValueError('PRIVATE_failure')

    with bind_tool_effect_turn((turn, None)):
        with pytest.raises(ToolEffectOutcomeUnconfirmed) as wrapped:
            await _effect(owner, fail)
    claim_id = await _claim_id(owner)
    site, = wrapped.value.sites
    assert site == ToolEffectUncertaintySite('claimed_effect', turn.attempt.attempt_id,
                                             claim_id, 'UNCONFIRMED', TOOL)
    assert turn.uncertainty_sites == [site]

    with pytest.raises(ToolEffectOutcomeUnconfirmed) as ended:
        await turn.close()
    assert ended.value.sites == (site,) and ended.value.sites[0] is site
    described = describe_tool_effect_causes(ended.value)
    assert described.count(f'[phase=claimed_effect attempt={turn.attempt.attempt_id} '
                           f'claim={claim_id} claim_state=UNCONFIRMED tool={TOOL}]') == 1
    assert 'PRIVATE' not in described and _ends_502(ended.value)


async def test_an_original_terminal_is_not_decorated_but_the_journals_own_end_names_it(owner):
    """A reconciliation-required error stays unwrapped; its site is still recorded."""
    turn = await _admit(owner)
    original = ResourceOutcomeUnknown('PRIVATE_lost_reply')

    async def lose():
        raise original

    with bind_tool_effect_turn((turn, None)):
        with pytest.raises(ResourceOutcomeUnknown) as raised:
            await _effect(owner, lose)
    assert raised.value is original and 'sites' not in vars(original)
    claim_id = await _claim_id(owner)
    site, = turn.uncertainty_sites
    assert site == ToolEffectUncertaintySite('claimed_effect', turn.attempt.attempt_id,
                                             claim_id, 'UNCONFIRMED', TOOL)
    # Turn output after it is refused by the journal's own instance, which names it.
    with pytest.raises(ToolEffectOutcomeUnconfirmed) as refused:
        turn.require_confirmed()
    assert refused.value.sites == (site,) and refused.value.__cause__ is original
    assert (f'[phase=claimed_effect attempt={turn.attempt.attempt_id} claim={claim_id} '
            f'claim_state=UNCONFIRMED tool={TOOL}]') in describe_tool_effect_causes(refused.value)

    with pytest.raises(ResourceOutcomeUnknown) as ended:
        await turn.close(original)
    # The original terminal leaves unchanged, so it carries no site: the
    # invoke line names its class and raise site, never its content.
    assert ended.value is original and 'sites' not in vars(original)
    assert turn.uncertainty_sites == [site]
    described = describe_tool_effect_causes(ended.value)
    assert 'phase=' not in described and 'PRIVATE' not in described
    assert 'kestrel_sdk.resources.ResourceOutcomeUnknown@' in described
    assert _ends_502(ended.value)


async def test_an_uncertain_claim_admission_names_its_phase_tool_and_attempt(owner, monkeypatch):
    """The journal could not tell whether it admitted a claim: no claim id exists."""
    turn = await _admit(owner)
    original = ResourceOutcomeUnknown('PRIVATE_admission_reply_lost')

    async def unknown_claim(*_args, **_kwargs):
        raise original

    async def never():
        raise AssertionError('an unadmitted effect must not start')

    monkeypatch.setattr(owner.tool_effect_store, 'claim', unknown_claim)
    with bind_tool_effect_turn((turn, None)):
        with pytest.raises(ResourceOutcomeUnknown) as raised:
            await _effect(owner, never)
    assert raised.value is original and 'sites' not in vars(original)
    site, = turn.uncertainty_sites
    assert site == ToolEffectUncertaintySite('claim_admission', turn.attempt.attempt_id,
                                             None, None, TOOL)

    with pytest.raises(ToolEffectOutcomeUnconfirmed) as refused:
        turn.require_confirmed()
    described = describe_tool_effect_causes(refused.value)
    assert f'[phase=claim_admission attempt={turn.attempt.attempt_id} tool={TOOL}]' in described
    assert 'claim=' not in described and 'PRIVATE' not in described
    assert _ends_502(refused.value)
    with pytest.raises(ResourceOutcomeUnknown):
        await turn.close(original)


async def test_a_nested_turns_terminal_names_its_phase_and_attempt_on_its_parents_end(owner):
    """A subagent's turn ended on a reconciliation-required error no claim raised."""
    turn = await _admit(owner)
    original = ResourceOutcomeUnknown('PRIVATE_nested_terminal')
    with bind_tool_effect_turn((turn, None)):
        nested = await _admit(owner, key='sites-nested-terminal-op')
        with pytest.raises(ResourceOutcomeUnknown) as ended_nested:
            await nested.close(original)
    assert ended_nested.value is original and 'sites' not in vars(original)
    site, = turn.uncertainty_sites
    assert site == ToolEffectUncertaintySite('turn_terminal', nested.attempt.attempt_id)

    with pytest.raises(ToolEffectOutcomeUnconfirmed) as refused:
        turn.require_confirmed()
    described = describe_tool_effect_causes(refused.value)
    assert f'[phase=turn_terminal attempt={nested.attempt.attempt_id}]' in described
    assert turn.attempt.attempt_id not in described and 'PRIVATE' not in described
    assert _ends_502(refused.value)
    with pytest.raises(ResourceOutcomeUnknown):
        await turn.close(original)


async def test_a_native_scope_uncertainty_names_its_phase_and_attempt(owner):
    """A native task's commit uncertainty is recorded unwrapped, as control.

    It is named on the instance ``require_confirmed`` raises. That instance
    carries execution control, so the invoke endpoint re-raises it as
    ``execution_control`` and it never reaches the 502 log.
    """
    turn = await _admit(owner)

    async def native_commit():
        raise ExecutionCommitOutcomeError('unknown')

    with bind_tool_effect_turn((turn, None)):
        child = create_owned_task(native_commit())
    while not child.done():
        await asyncio.sleep(0)
    with pytest.raises(ToolEffectOutcomeUnconfirmed) as ended:
        turn.require_confirmed()
    site, = ended.value.sites
    assert site == ToolEffectUncertaintySite('native_scope', turn.attempt.attempt_id)
    recorded, = turn.unconfirmed
    assert type(recorded) is not ToolEffectOutcomeUnconfirmed and 'sites' not in vars(recorded)
    described = describe_tool_effect_causes(ended.value)
    assert f'[phase=native_scope attempt={turn.attempt.attempt_id}]' in described
    assert described.startswith('commit_outcome=unknown ')
    assert is_execution_control_error(ended.value) and tool_effect_api_error(ended.value) is None

    with pytest.raises(BaseException) as closed:
        await turn.close(ended.value)
    assert any(carrier is ended.value for carrier in execution_evidence_carriers(closed.value))
    # Observing the journal's own end again records no new uncertainty.
    assert turn.uncertainty_sites == [site]


async def test_a_failed_settlement_records_a_started_site(owner):
    """A claim that could not settle keeps STARTED, and the journal's end names it."""
    turn = await _admit(owner)
    db = owner.tool_effect_store.database

    async def succeed():
        return {'success': True}

    await db.execute("CREATE TRIGGER reject_sites_settlement BEFORE UPDATE ON tool_effect_claims "
                     "BEGIN SELECT RAISE(ABORT, 'PRIVATE settlement refusal'); END")
    try:
        with bind_tool_effect_turn((turn, None)):
            with pytest.raises(BaseException):
                await _effect(owner, succeed)
        assert await db.fetchone('SELECT state FROM tool_effect_claims') == ('STARTED',)
        claim_id = await _claim_id(owner)
        site, = turn.uncertainty_sites
        assert site == ToolEffectUncertaintySite('claim_settlement', turn.attempt.attempt_id,
                                                 claim_id, 'STARTED', TOOL)
        with pytest.raises(ToolEffectOutcomeUnconfirmed) as refused:
            turn.require_confirmed()
    finally:
        await db.execute('DROP TRIGGER reject_sites_settlement')
        with pytest.raises(BaseException) as closed:
            await turn.close()
    named = describe_tool_effect_causes(refused.value)
    assert (f'[phase=claim_settlement attempt={turn.attempt.attempt_id} claim={claim_id} '
            f'claim_state=STARTED tool={TOOL}]') in named
    assert 'PRIVATE' not in named
    assert _ends_502(refused.value)
    # The refused write fence is execution control: the turn's end re-raises
    # it as control, which the invoke endpoint never turns into a 502.
    assert is_execution_control_error(closed.value) and tool_effect_api_error(closed.value) is None


async def test_a_nested_turn_records_into_its_parents_sites(owner):
    turn = await _admit(owner)
    with bind_tool_effect_turn((turn, None)):
        nested = await _admit(owner, key='sites-nested-op')
    assert nested.uncertainty_sites is turn.uncertainty_sites
    assert nested.unconfirmed is turn.unconfirmed
    await nested.close()
    await turn.close()


async def test_a_claimed_effect_that_ran_an_uncertain_nested_turn_names_its_own_claim(owner):
    """The nested turn's end carries the leaf's site, and the claim around it
    settles uncertain too: both claims are named, each once."""
    turn = await _admit(owner)

    async def fail():
        raise ValueError('PRIVATE_leaf_failure')

    async def delegate():
        nested = await _admit(owner, key='sites-delegated-op')
        with bind_tool_effect_turn((nested, None)):
            with pytest.raises(ToolEffectOutcomeUnconfirmed):
                await execute_tool_effect(owner, registration=['LeafFeature', 'leaf_write'],
                    arguments={'body': 'PRIVATE_leaf_arg'}, execute=fail,
                    validate_registration=_static_registration)
        await nested.close()

    with bind_tool_effect_turn((turn, None)):
        with pytest.raises(ToolEffectOutcomeUnconfirmed) as raised:
            await _effect(owner, delegate)
    leaf_site, = raised.value.sites
    assert leaf_site.tool == 'LeafFeature/leaf_write'
    rows = dict(await owner.tool_effect_store.database.fetchall(
        'SELECT claim_id, state FROM tool_effect_claims'))
    assert sorted(rows.values()) == ['UNCONFIRMED', 'UNCONFIRMED']
    [outer_claim] = [claim_id for claim_id in rows if claim_id != leaf_site.claim_id]
    outer_site = ToolEffectUncertaintySite('claimed_effect', turn.attempt.attempt_id,
                                           outer_claim, 'UNCONFIRMED', TOOL)
    assert turn.uncertainty_sites == [leaf_site, outer_site]

    with pytest.raises(ToolEffectOutcomeUnconfirmed) as ended:
        await turn.close()
    described = describe_tool_effect_causes(ended.value)
    for site in (leaf_site, outer_site):
        assert described.count(f'claim={site.claim_id} ') == 1
    assert 'PRIVATE' not in described and _ends_502(ended.value)


async def test_sites_another_turn_recorded_do_not_hide_a_new_uncertainty(owner):
    """Only sites this turn recorded mark an error as already recorded."""
    turn = await _admit(owner)
    other_attempt = '5d1e7c3a-2b4f-4e6a-8c9d-1f0e2a3b4c5d'
    foreign = ToolEffectOutcomeUnconfirmed('tool_effect_outcome_unconfirmed')
    foreign.sites = (ToolEffectUncertaintySite('claimed_effect', other_attempt),)
    with bind_tool_effect_turn((turn, None)):
        assert record_tool_effect_completion_failure(owner, foreign) is foreign
    site, = turn.uncertainty_sites
    assert site == ToolEffectUncertaintySite('completion_failure', turn.attempt.attempt_id)

    with pytest.raises(ToolEffectOutcomeUnconfirmed) as ended:
        await turn.close()
    assert ended.value.sites == (site,)
    assert f'phase=completion_failure attempt={turn.attempt.attempt_id}]' in (
        describe_tool_effect_causes(ended.value))


async def test_a_nested_turns_claim_site_reaches_its_parents_end(owner):
    """Sites are shared with the parent, and keep the nested attempt that recorded them."""
    turn = await _admit(owner)
    original = ResourceOutcomeUnknown('PRIVATE_nested_lost_reply')

    async def lose():
        raise original

    with bind_tool_effect_turn((turn, None)):
        nested = await _admit(owner, key='sites-nested-op')
        with bind_tool_effect_turn((nested, None)):
            with pytest.raises(ResourceOutcomeUnknown):
                await _effect(owner, lose)
        with pytest.raises(ResourceOutcomeUnknown):
            await nested.close(original)
    site, = turn.uncertainty_sites
    assert site.phase == 'claimed_effect'
    assert site.attempt_id == nested.attempt.attempt_id != turn.attempt.attempt_id
    with pytest.raises(ToolEffectOutcomeUnconfirmed) as refused:
        turn.require_confirmed()
    described = describe_tool_effect_causes(refused.value)
    assert f'attempt={nested.attempt.attempt_id} ' in described
    assert turn.attempt.attempt_id not in described
    with pytest.raises(ResourceOutcomeUnknown):
        await turn.close(original)
