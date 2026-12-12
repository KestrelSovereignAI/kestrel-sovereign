"""Own the exact native Session Manager plugin behind an admitted SSM lane."""

import asyncio
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import tempfile

from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown, ResourceUnsupported
from kestrel_sovereign._async_ownership import (
    OwnedOperation, await_owned_operation, await_owned_task, create_owned_task, raise_owned_outcome,
    run_blocking_operation,
)
from kestrel_sovereign.execution_custody import execution_terminal_error
from .aws_ssm import AwsSsmStartedForward


@dataclass(frozen=True)
class AwsSsmPlugin:
    executable: Path
    sha256: str
    profile: str

    def __post_init__(self):
        if (not self.executable.is_absolute() or not re.fullmatch(r"[a-f0-9]{64}", self.sha256)
                or not re.fullmatch(r"[A-Za-z0-9_+=,.@-]{1,128}", self.profile)):
            raise ResourceUnsupported("restricted native Session Manager plugin configuration required")

    def require_executable(self) -> None:
        try:
            with self.executable.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError:
            raise ResourceUnsupported("reviewed Session Manager plugin executable unavailable") from None
        if digest != self.sha256:
            raise ResourceUnsupported("reviewed Session Manager plugin executable changed")


class AwsSsmPluginProcess:
    """Own one original plugin subprocess, stdout reader, and private work directory."""

    def __init__(self, plugin: AwsSsmPlugin, forward: AwsSsmStartedForward):
        self._plugin, self._forward = plugin, forward
        self._identity = forward.identity
        self._process = self._reader = self._directory = None
        self._retirement = None
        self._opened = self._stopped = False
        self._lifetime = asyncio.Lock()

    async def open(self, current) -> None:
        async with self._lifetime:
            if self._opened or self._stopped:
                raise ResourceConflict("original Session Manager plugin start was already issued")
            try:
                await self._open(current)
            except BaseException as failure:
                try:
                    await self._stop()
                except BaseException as cleanup:
                    raise execution_terminal_error(failure, cleanup, retain_originals=True)
                raise

    async def _open(self, current) -> None:
        self._opened = True
        forward, self._forward = self._forward, None
        await run_blocking_operation(self._plugin.require_executable)
        current()
        # The plugin appends an internal Unix socket filename to TMPDIR.
        self._directory = tempfile.TemporaryDirectory(prefix="kestrel-ssm-", dir="/tmp")
        arguments, response_env = forward.plugin_invocation(
            self._plugin.executable, profile=self._plugin.profile,
        )
        del forward
        environment = {
            "HOME": os.environ.get("HOME", ""), "PATH": os.defpath,
            "TMPDIR": self._directory.name, "AWS_EC2_METADATA_DISABLED": "true", **response_env,
        }

        async def spawn():
            current()
            self._process = await asyncio.create_subprocess_exec(
                *arguments, env=environment, cwd=self._directory.name,
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL, limit=2048,
            )

        try:
            outcome = await await_owned_operation(spawn(), retain_originals=True, cancel_on_caller_cancellation=False)
        finally:
            environment.clear()
            response_env.clear()
        raise_owned_outcome(outcome, operation="original native Session Manager plugin launch")
        identity = self._identity
        expected = f"Port {identity.plan.local_port} opened for sessionId {identity.session_id}.".encode("ascii")
        try:
            async with asyncio.timeout(20):
                for _ in range(25):
                    line = await self._process.stdout.readline()
                    if not line:
                        break
                    if line.rstrip(b"\r\n") == expected:
                        current()
                        self._reader = create_owned_task(self._discard_output(), retain_originals=True,
                                                         name="original-session-manager-output-reader")
                        return
        except (TimeoutError, ValueError):
            raise ResourceOutcomeUnknown("original Session Manager plugin listener is unconfirmed") from None
        raise ResourceOutcomeUnknown("original Session Manager plugin listener is unconfirmed")

    async def _discard_output(self):
        while await self._process.stdout.read(4096):
            pass

    async def stop(self) -> None:
        """Join the owned process after the original remote close was issued."""
        async with self._lifetime:
            await self._stop()

    async def _stop(self) -> None:
        if self._stopped:
            return

        async def retire():
            process = self._process
            if process is not None:
                if process.returncode is None:
                    try:
                        # The SDK owns remote TerminateSession. A graceful
                        # plugin signal can issue a second service termination.
                        process.kill()
                    except ProcessLookupError:
                        pass
                async with asyncio.timeout(10):
                    if self._reader is None:
                        await self._discard_output()
                    else:
                        result = await await_owned_task(self._reader, cancel_on_caller_cancellation=False)
                        raise_owned_outcome(result, operation="original Session Manager plugin stdout")
                    await process.wait()
            if self._directory is not None:
                self._directory.cleanup()
            self._stopped = True

        try:
            if self._retirement is None:
                self._retirement = OwnedOperation(retire(), retain_originals=True,
                                                  name="original-native-ssm-retirement")
            outcome = await self._retirement.observe(cancel_on_caller_cancellation=False)
            raise_owned_outcome(outcome, operation="original native Session Manager plugin retirement")
        except TimeoutError:
            raise ResourceOutcomeUnknown("original Session Manager plugin retirement is unconfirmed") from None
