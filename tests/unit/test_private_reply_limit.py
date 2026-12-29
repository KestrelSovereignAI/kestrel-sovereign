"""One channel notice needs the exact full assistant row in the original chat."""

from inspect import signature
from uuid import uuid4

import pytest

from kestrel_sovereign.privacy import PrivacyMode
from kestrel_sovereign.services.channel_runtime import (
    PlainReplyLimit,
    _PrivateInvocation,
)
from kestrel_sovereign.services.private_channel import TurnRefused
from kestrel_sovereign.storage.async_storage import AsyncStorage
from kestrel_sovereign.storage.privacy_wrapper import PrivacyEnforcingStorage
from kestrel_sovereign.storage.turn_provenance import (
    WakeReplyReceipt,
    wake_reply_metadata,
)


@pytest.mark.parametrize(
    "maximum,notice",
    [(True, "a"), (0, "a"), (-1, "a"), (2, "  "), (2, None), (2, "abc")],
)
def test_notice_must_fit(maximum, notice):
    with pytest.raises(ValueError):
        PlainReplyLimit(maximum, notice)


def test_private_dispatcher_cannot_publish_row_receipt():
    parameters = signature(_PrivateInvocation.process_input).parameters
    assert "wake_reply" not in parameters
    assert all(p.kind != p.VAR_KEYWORD for p in parameters.values())


@pytest.mark.asyncio
async def test_overflow_requires_readable_exact_row(tmp_path):
    raw = await AsyncStorage.create_sqlite(str(tmp_path / "history.db"), agent_id="owner")
    try:
        storage = PrivacyEnforcingStorage(raw)
        limit = PlainReplyLimit(4, "Long")
        session_id, signal_id = str(uuid4()), str(uuid4())
        receipt = WakeReplyReceipt(signal_id)
        answer = "á" * 5

        async def project(text=answer, reader=storage):
            return await limit.project(text, storage=reader, receipt=receipt, session_id=session_id)

        # Exact boundary and shorter text travel unchanged, including in volatile mode.
        assert await project("á" * 4) == "á" * 4
        assert await project("ok") == "ok"
        for invalid in (None, True, 0, -1, 0.5, 100):
            receipt.message_id = invalid
            with pytest.raises(TurnRefused):
                await project()

        async def write(*, role="assistant", content=answer, session=session_id, signal=signal_id):
            receipt.message_id = await storage.add_conversation(
                role,
                content,
                session_id=session,
                metadata=wake_reply_metadata(signal),
                embed=False,
            )

        for drift in (
            {"role": "user"},
            {"content": "other"},
            {"session": str(uuid4())},
            {"signal": "other"},
        ):
            await write(**drift)
            with pytest.raises(TurnRefused):
                await project()

        await write()
        stored = receipt.message_id
        await write(content="newer")
        receipt.message_id = stored
        assert await project() == "Long"
        assert (await storage.get_conversation_message(stored))["content"] == answer
        for mode in (PrivacyMode.ISOLATED, PrivacyMode.EPHEMERAL):
            with pytest.raises(TurnRefused):
                await project(reader=PrivacyEnforcingStorage(raw, mode))
        assert await storage.archive_conversation_session(session_id, "owner") > 0
        with pytest.raises(TurnRefused):
            await project()
    finally:
        await raw.close()
