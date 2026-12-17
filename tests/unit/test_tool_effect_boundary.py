"""The effect-boundary mark on ``execute_tool_effect`` (#4096, ruling R11).

A raised exception is an uncertain effect only if the effect may have begun.
A tool that declares a boundary marks it at the last point before its first
side effect. An ordinary failure raised before the mark settles
``RETURNED_ERROR`` and fences nothing; one raised after it settles
``UNCONFIRMED`` and fences the turn; a tool that declares no boundary keeps
the original rule. These are the journal's own cases, with the gates and the
backend written out in each test. ``test_computer_use_effect_boundary.py``
drives the same rule through ComputerUse and the direct-tool door.
"""

import asyncio
import errno
from unittest.mock import MagicMock

import pytest
import pytest_asyncio

from kestrel_sdk.resources import ResourceOutcomeUnknown
from kestrel_sovereign.tools.effect_journal import (
    ToolEffectBoundary, ToolEffectOutcomeUnconfirmed, admit_tool_effect_turn,
    bind_tool_effect_turn, declares_effect_boundary, execute_tool_effect,
    mark_tool_effect_boundary, refused_before_effect, tool_effect_boundary,
)


pytestmark = pytest.mark.timeout(30)


def _static_registration() -> None:
    """The synthetic registrations in this suite never change."""


@pytest_asyncio.fixture
async def owner(native_tool_effect_agent):
    yield await native_tool_effect_agent(did='did:test:effect-boundary')


async def _admit(owner, key='boundary-op'):
    return await admit_tool_effect_turn(
        owner, namespace=['caller', 'sovereign', 'api_key', 'boundary-user'],
        client_key=key, request={'input': 'boundary-input', 'session_id': None},
        invocation_id='boundary-invocation',
    )


async def _claims(owner):
    return await owner.tool_effect_store.database.fetchall(
        'SELECT state FROM tool_effect_claims ORDER BY rowid')


def _name_too_long():
    """The 2026-11-14 shape: a path probe refusing a 372-byte component."""
    return OSError(errno.ENAMETOOLONG, 'File name too long', 'x' * 372)


async def _run(owner, execute, *, boundary, registration='boundary-tool'):
    return await execute_tool_effect(owner, registration=registration, arguments={},
        execute=execute, validate_registration=_static_registration,
        effect_boundary=boundary)


@pytest.mark.asyncio
async def test_a_raise_before_the_mark_is_a_known_failure_and_the_turn_continues(owner, tmp_path):
    """Test 5. The gate raises before the tool marks its boundary: the claim
    is ``RETURNED_ERROR``, nothing is fenced, the original exception reaches
    the caller, and the next call in the same turn runs."""
    turn = await _admit(owner)
    effects = tmp_path / 'effects'
    refusal = _name_too_long()

    async def gates():
        raise refusal

    async def tool():
        await gates()
        mark_tool_effect_boundary()
        effects.write_text('first call ran')
        return {'success': True}

    async def next_call():
        effects.write_text('next call ran')
        return {'success': True}

    with bind_tool_effect_turn((turn, None)):
        with pytest.raises(OSError) as raised:
            await _run(owner, tool, boundary=ToolEffectBoundary())
        assert raised.value is refusal
        assert turn.unconfirmed == []
        assert await _run(owner, next_call, boundary=None,
            registration='next-tool') == {'success': True}
    await turn.close()
    assert effects.read_text() == 'next call ran'
    assert await _claims(owner) == [('RETURNED_ERROR',), ('RETURNED_OK',)]


@pytest.mark.asyncio
async def test_a_raise_after_the_mark_is_uncertain_and_fences_the_turn(owner, tmp_path):
    """Test 6. The raise comes from the backend call itself, after the mark:
    the claim is ``UNCONFIRMED`` and the turn admits no further call."""
    turn = await _admit(owner)
    effects = tmp_path / 'effects'
    lost = OSError(errno.EIO, 'Input/output error')

    async def backend():
        effects.write_text('partly written')
        raise lost

    async def tool():
        mark_tool_effect_boundary()
        await backend()
        return {'success': True}

    async def must_not_run():
        effects.write_text('fenced call ran')
        return {'success': True}

    with bind_tool_effect_turn((turn, None)):
        with pytest.raises(ToolEffectOutcomeUnconfirmed) as raised:
            await _run(owner, tool, boundary=ToolEffectBoundary())
        assert raised.value.__cause__ is lost
        assert len(turn.unconfirmed) == 1
        with pytest.raises(ToolEffectOutcomeUnconfirmed):
            await _run(owner, must_not_run, boundary=None, registration='fenced-tool')
    with pytest.raises(ToolEffectOutcomeUnconfirmed):
        await turn.close()
    assert effects.read_text() == 'partly written'
    assert await _claims(owner) == [('UNCONFIRMED',)]


@pytest.mark.asyncio
async def test_a_tool_that_declares_no_boundary_keeps_the_original_rule(owner):
    """Test 7. No declared boundary: the same pre-effect raise is
    ``UNCONFIRMED``. A mark from an undeclared tool changes nothing, and the
    exemption is never read from the exception's type."""
    turn = await _admit(owner)

    async def tool():
        raise _name_too_long()

    with bind_tool_effect_turn((turn, None)):
        with pytest.raises(ToolEffectOutcomeUnconfirmed):
            await _run(owner, tool, boundary=None)
        assert len(turn.unconfirmed) == 1
    with pytest.raises(ToolEffectOutcomeUnconfirmed):
        await turn.close()
    assert await _claims(owner) == [('UNCONFIRMED',)]


@pytest.mark.asyncio
async def test_cancellation_before_the_mark_is_unchanged(owner):
    """Cancellation is terminal: before the mark it still settles
    ``UNCONFIRMED`` and propagates as itself."""
    turn = await _admit(owner)
    stop = asyncio.CancelledError('caller withdrew')

    async def tool():
        raise stop

    with bind_tool_effect_turn((turn, None)):
        with pytest.raises(asyncio.CancelledError) as raised:
            await _run(owner, tool, boundary=ToolEffectBoundary())
        assert raised.value is stop
        assert turn.unconfirmed == [stop]
    with pytest.raises(BaseException):
        await turn.close()
    assert await _claims(owner) == [('UNCONFIRMED',)]


@pytest.mark.asyncio
async def test_observed_uncertainty_before_the_mark_still_fences(owner):
    """An error that carries an observed unknown outcome is uncertain on
    either side of the mark; the boundary cannot clear evidence."""
    turn = await _admit(owner)

    async def tool():
        raise RuntimeError('wrapper') from ResourceOutcomeUnknown('nested outcome lost')

    with bind_tool_effect_turn((turn, None)):
        with pytest.raises(BaseException):
            await _run(owner, tool, boundary=ToolEffectBoundary())
        assert turn.unconfirmed
    with pytest.raises(BaseException):
        await turn.close()
    assert await _claims(owner) == [('UNCONFIRMED',)]


@pytest.mark.asyncio
async def test_a_journaled_effect_inside_the_handler_marks_its_boundary(owner, tmp_path):
    """A nested claim that started is the enclosing call's effect too, so a
    raise after it is uncertain even though the tool never marked."""
    turn = await _admit(owner)
    effects = tmp_path / 'nested'
    boundary = ToolEffectBoundary()

    async def nested():
        effects.write_text('nested effect')
        return {'success': True}

    async def tool():
        await _run(owner, nested, boundary=None, registration='nested-tool')
        raise RuntimeError('failed after a nested effect')

    with bind_tool_effect_turn((turn, None)):
        with pytest.raises(ToolEffectOutcomeUnconfirmed):
            await _run(owner, tool, boundary=boundary)
    with pytest.raises(ToolEffectOutcomeUnconfirmed):
        await turn.close()
    assert boundary.marked is True
    assert effects.read_text() == 'nested effect'
    # The enclosing claim is written before its handler runs the nested one.
    assert await _claims(owner) == [('UNCONFIRMED',), ('RETURNED_OK',)]


def test_a_boundary_is_declared_only_by_the_selected_tool():
    """Only an explicit declaration creates a boundary; a mark outside a
    claimed call is a no-op."""
    @declares_effect_boundary
    async def declared():
        return None

    declaring = MagicMock()
    declaring.declares_effect_boundary = True
    assert isinstance(tool_effect_boundary(declaring), ToolEffectBoundary)
    assert tool_effect_boundary(declaring) is not tool_effect_boundary(declaring)
    assert tool_effect_boundary(MagicMock()) is None
    assert tool_effect_boundary(object()) is None
    assert declared._kestrel_tool_effect_boundary is True
    mark_tool_effect_boundary()


def test_refused_before_effect_reads_the_boundary_not_the_error_type():
    error = _name_too_long()
    assert refused_before_effect(ToolEffectBoundary(), error) is True
    assert refused_before_effect(ToolEffectBoundary(marked=True), error) is False
    assert refused_before_effect(None, error) is False
    assert refused_before_effect(ToolEffectBoundary(), None) is False
    assert refused_before_effect(ToolEffectBoundary(), asyncio.CancelledError()) is False
    assert refused_before_effect(ToolEffectBoundary(), ResourceOutcomeUnknown('lost')) is False
