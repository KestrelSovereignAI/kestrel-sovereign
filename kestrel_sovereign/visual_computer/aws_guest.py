"""One-shot guest bootstrap of the fixed browser and broker profile."""

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
import os
from pathlib import Path

from pydantic import SecretStr
from kestrel_sdk.computer_use import EnvironmentLease, EnvironmentRequest, SessionRequest
from kestrel_sdk.resources import ResourceConflict, ResourceUnsupported

from kestrel_sovereign.execution_custody import execution_terminal_error
from .aws_ec2_launch import AwsEc2PilotWorker
from .docker import DockerBoundary, _identity
from .local_worker import _LocalWorkerResources
from .worker_profile import IMAGE, LocalWorkerProfile


@dataclass(frozen=True)
class GuestBrokerCertificates:
    client_ca: str = field(repr=False)
    client_sha256: str
    roles: dict = field(repr=False)


class AwsGuestBootstrap:
    """Guest-local constructor and closer for one already accepted lease.

    The trusted guest entry point supplies authenticated bootstrap input.
    This class has no SSM, network-listener or credential-discovery code.
    """

    def __init__(self, *, docker_socket: str, profile: LocalWorkerProfile, claim_file: Path,
                 approved_browser_image: str | None = None):
        if (type(profile) is not LocalWorkerProfile or not profile.fixed_loopback_ports
                or not claim_file.is_absolute()):
            raise ResourceUnsupported("fixed guest worker profile and original claim file required")
        self._boundary, self._profile, self._claim_file = DockerBoundary(docker_socket), profile, claim_file
        self._approved_browser_image = approved_browser_image or profile.browser_image
        if not IMAGE.fullmatch(self._approved_browser_image):
            raise ResourceUnsupported("original pinned browser image required")
        self._resources = None
        self._used = False
        self._active = False

    def _worker_inputs(self):
        self._require_origin()
        return self._boundary, self._profile, self._identity

    def _check_original(self):
        if not self._active or asyncio.get_running_loop() is not self._loop:
            raise ResourceConflict("original AWS guest bootstrap is inactive")
        self._current()
        if datetime.now(UTC) >= self._deadline:
            raise ResourceConflict("original AWS guest bootstrap expired")

    def _require_origin(self):
        self._check_original()
        if asyncio.current_task() is not self._task:
            raise ResourceConflict("original AWS guest bootstrap task differs")

    async def _before_first_create(self):
        self._require_origin()
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        try:
            descriptor = os.open(self._claim_file, flags, 0o600)
        except FileExistsError:
            raise ResourceConflict("AWS guest worker bootstrap was already claimed") from None
        # The claim precedes the first Docker effect and survives a lost ACK.
        os.close(descriptor)
        self._check_original()

    @asynccontextmanager
    async def run(
        self, worker: AwsEc2PilotWorker, request: EnvironmentRequest, lease: EnvironmentLease,
        session: SessionRequest, *, credential: SecretStr, certificates: GuestBrokerCertificates,
        current: Callable[[], None],
    ):
        worker.require_original_lease(request, lease)
        if (self._used or lease.state not in {"pending", "ready"}
                or session.lease_id != lease.lease_id or session.scope != lease.scope
                or session.surface != "browser" or not datetime.now(UTC) < session.expires_at <= lease.expires_at
                or session.required_capabilities != request.required_capabilities
                or "takeover" in session.required_capabilities
                or request.image != self._approved_browser_image
                or type(credential) is not SecretStr or not credential.get_secret_value()
                or type(certificates) is not GuestBrokerCertificates):
            raise ResourceConflict("AWS guest bootstrap differs from the original browser session")
        self._used, self._active = True, True
        self._task, self._loop = asyncio.current_task(), asyncio.get_running_loop()
        self._current, self._deadline = current, session.expires_at
        self._identity = _identity(request.scope, request.request_id)
        failure = None
        try:
            self._resources = _LocalWorkerResources(self)
            await self._resources.create()
            await self._resources._bootstrap_worker(
                session, credential.get_secret_value(), client_ca=certificates.client_ca,
                client_sha256=certificates.client_sha256, roles=certificates.roles,
            )
            await self._resources.verify_live(self._check_original)
            yield self._resources
        except BaseException as error:
            failure = error
            raise
        finally:
            self._active = False
            if self._resources is not None:
                try:
                    await self._resources.close()
                except BaseException as cleanup:
                    raise execution_terminal_error(failure, cleanup, retain_originals=True)
