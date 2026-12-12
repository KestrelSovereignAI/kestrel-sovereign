"""Host ownership of one authenticated guest bootstrap stream."""

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown

from kestrel_sovereign._async_ownership import await_owned_operation, raise_owned_outcome
from kestrel_sovereign.execution_custody import execution_terminal_error
from .aws_guest_entry import MAX_FRAME, RETIRE_FRAME, seal_enrollment
from .worker_stream import join_original_writer_close


_READY = b'{"schema_version":1,"ready":true}\n'
_RETIRED = b'{"schema_version":1,"retired":true}\n'


@asynccontextmanager
async def enrolled_guest(identity, enrollment, signer, *, current):
    """Own the original loopback stream until the guest acknowledges retirement."""
    plan = identity.plan
    if plan.lane != "bootstrap" or plan.worker != enrollment.worker:
        raise ResourceConflict("original SSM enrollment tunnel differs")
    writer = None
    failure = None
    try:
        current()
        bounded_start = min(enrollment.request.ready_timeout_seconds,
                            (enrollment.session.expires_at - datetime.now(UTC)).total_seconds())
        if bounded_start <= 0:
            raise ResourceConflict("original EC2 enrollment has expired")
        try:
            async with asyncio.timeout(bounded_start):
                reader, writer = await asyncio.open_connection("127.0.0.1", plan.local_port, limit=MAX_FRAME)
                challenge = await reader.readline()
                current()
                writer.write(seal_enrollment(challenge, enrollment, signer))
                await writer.drain()
                if await reader.readline() != _READY:
                    raise ResourceOutcomeUnknown("original EC2 guest startup is unconfirmed")
                current()
        except (OSError, TimeoutError, ValueError, TypeError):
            raise ResourceOutcomeUnknown("original EC2 guest startup is unconfirmed") from None
        try:
            yield
        except BaseException as original:
            failure = original
            raise
        finally:
            try:
                result = await await_owned_operation(_retire(reader, writer, enrollment.session.expires_at),
                    retain_originals=True, cancel_on_caller_cancellation=False,
                    name="original-ec2-guest-retirement")
                raise_owned_outcome(result, operation="original EC2 guest retirement")
            except BaseException as cleanup:
                if failure is not None:
                    raise execution_terminal_error(failure, cleanup, retain_originals=True)
                raise
    except BaseException as original:
        failure = original
        raise
    finally:
        if writer is not None:
            try:
                writer.close()
                closed = await await_owned_operation(join_original_writer_close(writer),
                    retain_originals=True, cancel_on_caller_cancellation=False,
                    name="original-ec2-guest-stream-close")
                raise_owned_outcome(closed, operation="original EC2 guest stream close")
            except BaseException as cleanup:
                if failure is not None:
                    raise execution_terminal_error(failure, cleanup, retain_originals=True)
                raise


async def _retire(reader, writer, deadline):
    # A regular data frame preserves the return path through the port forward.
    # The AWS plugin can close both directions when it sees input EOF.
    try:
        async with asyncio.timeout(65):
            if datetime.now(UTC) < deadline:
                writer.write(RETIRE_FRAME)
                await writer.drain()
            if await reader.readline() != _RETIRED or await reader.read(1) != b"":
                raise ResourceOutcomeUnknown("original EC2 guest retirement is unconfirmed")
    except (OSError, TimeoutError, ValueError):
        raise ResourceOutcomeUnknown("original EC2 guest retirement is unconfirmed") from None
