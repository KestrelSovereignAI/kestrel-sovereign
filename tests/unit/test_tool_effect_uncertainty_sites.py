"""The journal names where every uncertainty was recorded, wrapped or not (#4712).

A site is recorded whenever the journal records an uncertainty: when it wraps
an ordinary failure, and when it must keep an original terminal error
unwrapped. The instance the journal raises to end the turn carries every
site; a site an original terminal cannot carry is logged when the turn closes.
These run the real journal, store and native scope on an isolated SQLite
store; no external I/O.
"""

import asyncio
import logging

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
    execute_tool_effect,
)
from kestrel_sovereign.testing.fixtures import native_tool_effect_agent as native_tool_effect_agent


pytestmark = [pytest.mark.asyncio, pytest.mark.timeout(30)]

REGISTRATION = ['GitHubFeature', 'add_github_issue_comment']
TOOL = 'GitHubFeature/add_github_issue_comment'
JOURNAL_LOGGER = 'kestrel_sovereign.tools.effect_journal'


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


def _journal_lines(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == JOURNAL_LOGGER]


async def test_a_wrapped_failure_carries_its_site_to_the_end_of_the_turn(owner, caplog):
    caplog.set_level(logging.ERROR, logger=JOURNAL_LOGGER)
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
    assert 'PRIVATE' not in described
    # Its end carries the site, so the journal has nothing more to log.
    assert _journal_lines(caplog) == []


async def test_an_original_terminal_is_not_decorated_and_its_site_is_logged_at_close(owner, caplog):
    """The review's dead phases: a reconciliation-required error stays unwrapped."""
    caplog.set_level(logging.ERROR, logger=JOURNAL_LOGGER)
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

    with pytest.raises(ResourceOutcomeUnknown) as ended:
        await turn.close(original)
    # The original terminal leaves unchanged, so it cannot carry the site...
    assert ended.value is original and 'sites' not in vars(original)
    assert turn.uncertainty_sites == [site]
    # ...and the journal names it in the same content-free terms.
    line, = _journal_lines(caplog)
    assert line == ('Tool-effect attempt ended on an original terminal with uncertain effects: '
                    f'phase=claimed_effect attempt={turn.attempt.attempt_id} claim={claim_id} '
                    f'claim_state=UNCONFIRMED tool={TOOL}')
    assert tool_effect_api_error(ended.value).code == 'tool_effect_outcome_unconfirmed'


async def test_a_native_scope_uncertainty_names_its_phase_and_attempt(owner, caplog):
    """A native task's commit uncertainty is recorded unwrapped, as control.

    It is named on the instance ``require_confirmed`` raises. That instance
    carries execution control, so the invoke endpoint re-raises it as
    ``execution_control`` and it never reaches the 502 log.
    """
    caplog.set_level(logging.ERROR, logger=JOURNAL_LOGGER)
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
    assert _journal_lines(caplog) == []


async def test_a_failed_settlement_records_a_started_site(owner, caplog):
    caplog.set_level(logging.ERROR, logger=JOURNAL_LOGGER)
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
    finally:
        await db.execute('DROP TRIGGER reject_sites_settlement')
        with pytest.raises(BaseException) as closed:
            await turn.close()
    named = describe_tool_effect_causes(closed.value) + ' '.join(_journal_lines(caplog))
    assert (f'phase=claim_settlement attempt={turn.attempt.attempt_id} claim={claim_id} '
            f'claim_state=STARTED tool={TOOL}') in named
    assert 'PRIVATE' not in named


async def test_a_nested_turn_records_into_its_parents_sites(owner):
    turn = await _admit(owner)
    with bind_tool_effect_turn((turn, None)):
        nested = await _admit(owner, key='sites-nested-op')
    assert nested.uncertainty_sites is turn.uncertainty_sites
    assert nested.unconfirmed is turn.unconfirmed
    await nested.close()
    await turn.close()


async def test_a_nested_turns_site_is_logged_once_by_its_own_close(owner, caplog):
    """Sites are shared with the parent; each close logs only its own attempt's."""
    caplog.set_level(logging.ERROR, logger=JOURNAL_LOGGER)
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
    assert site.attempt_id == nested.attempt.attempt_id != turn.attempt.attempt_id
    with pytest.raises(ResourceOutcomeUnknown):
        await turn.close(original)

    line, = _journal_lines(caplog)
    assert f'attempt={nested.attempt.attempt_id} ' in line
    assert turn.attempt.attempt_id not in line
