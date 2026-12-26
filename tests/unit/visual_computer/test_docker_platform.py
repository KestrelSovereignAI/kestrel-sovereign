"""Fail-closed platform checks using synthetic daemon info."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from kestrel_sdk.resources import ResourceUnsupported

from kestrel_sovereign.visual_computer.docker import DockerBoundary
from kestrel_sovereign.visual_computer.docker_policy import (
    ADMITTED_ENGINE_VERSIONS,
    admitted_platform,
)
from kestrel_sovereign.visual_computer.local_worker import _LocalWorkerResources

REVIEWED = {
    "ServerVersion": "29.8.2",
    "OSType": "linux",
    "Architecture": "aarch64",
    "DefaultRuntime": "runc",
}


def boundary_with_info(info):
    boundary = DockerBoundary.__new__(DockerBoundary)
    boundary.invoke = AsyncMock(return_value=json.dumps(info).encode())
    return boundary


def test_the_admitted_engines_are_exactly_the_measured_releases():
    assert ADMITTED_ENGINE_VERSIONS == frozenset({"29.8.2", "29.10.2"})


@pytest.mark.parametrize("version", sorted(ADMITTED_ENGINE_VERSIONS))
@pytest.mark.asyncio
async def test_reviewed_platform_is_accepted(version):
    boundary = boundary_with_info({**REVIEWED, "ServerVersion": version})
    await boundary.platform()
    boundary.invoke.assert_awaited_once_with(["info", "--format", "{{json .}}"])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ServerVersion", "29.9.0"),
        ("ServerVersion", "29.10.3"),
        ("ServerVersion", "29.8.3"),
        ("ServerVersion", None),
        ("ServerVersion", ["29.8.2"]),
        ("ServerVersion", {"29.10.2": True}),
        ("OSType", "windows"),
        ("Architecture", "x86_64"),
        ("DefaultRuntime", "other"),
        ("DefaultRuntime", None),
    ],
)
@pytest.mark.asyncio
async def test_unreviewed_platform_is_rejected(field, value):
    info = {**REVIEWED, field: value}
    boundary = boundary_with_info(info)
    with pytest.raises(
        ResourceUnsupported,
        match="unsupported_docker_platform_requires_real_conformance",
    ):
        await boundary.platform()


@pytest.mark.asyncio
async def test_malformed_daemon_info_is_rejected():
    boundary = DockerBoundary.__new__(DockerBoundary)
    boundary.invoke = AsyncMock(return_value=b"not-json")
    with pytest.raises(ResourceUnsupported, match="unverified_docker_platform"):
        await boundary.platform()


@pytest.mark.parametrize("daemon_info", ["null", "[]", '"string"', "1", "true"])
@pytest.mark.asyncio
async def test_non_object_daemon_info_is_rejected(daemon_info):
    boundary = DockerBoundary.__new__(DockerBoundary)
    boundary.invoke = AsyncMock(return_value=daemon_info)
    with pytest.raises(ResourceUnsupported, match="unverified_docker"):
        await boundary.platform()


@pytest.mark.parametrize("info", [[], "29.10.2", None, 1])
def test_daemon_info_that_is_not_an_object_is_never_admitted(info):
    assert admitted_platform(info) is False


class _PastThePlatformCheck(Exception):
    """The worker asked for its images: the platform check admitted the daemon."""


def worker_with_info(info):
    resource = _LocalWorkerResources.__new__(_LocalWorkerResources)
    resource.profile = SimpleNamespace(image=lambda role: "image-" + role)
    commands = []

    async def command(arguments, **options):
        commands.append(arguments)
        if arguments == ["info", "--format", "{{json .}}"]:
            return json.dumps(info).encode()
        raise _PastThePlatformCheck

    resource._command = command
    return resource, commands


@pytest.mark.parametrize("version", sorted(ADMITTED_ENGINE_VERSIONS))
@pytest.mark.asyncio
async def test_the_two_domain_worker_admits_the_same_engines(version):
    resource, commands = worker_with_info({**REVIEWED, "ServerVersion": version})
    with pytest.raises(_PastThePlatformCheck):
        await _LocalWorkerResources.create(resource)
    assert commands[-1][:2] == ["image", "inspect"]


@pytest.mark.parametrize("version", ["29.9.0", "29.10.3", ["29.10.2"]])
@pytest.mark.asyncio
async def test_the_two_domain_worker_refuses_an_unmeasured_engine_before_any_resource(version):
    resource, commands = worker_with_info({**REVIEWED, "ServerVersion": version})
    with pytest.raises(
        ResourceUnsupported,
        match="unsupported_docker_platform_requires_native_conformance",
    ):
        await _LocalWorkerResources.create(resource)
    assert commands == [["info", "--format", "{{json .}}"]]
