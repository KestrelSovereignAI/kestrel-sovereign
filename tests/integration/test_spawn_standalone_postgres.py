"""The single-agent spawn manager owns distinct process lifetimes on PostgreSQL."""

import pytest

from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    ExecutionCustody,
    ProcessRuntimeExecutionFence,
    retire_process_runtime_custody,
)
from kestrel_sovereign.features.security.feature import SecurityFeature
from kestrel_sovereign.features.security.permissions import PermissionLevel
from kestrel_sovereign.features.spawn.feature import SpawnFeature
from kestrel_sovereign.multi_agent.config import LocalAgentConfig
from tests.integration.test_hosted_permission_store import (
    _bound_runtime,
    _Fence,
)
from tests.integration.test_hosted_permission_store import (
    hosted as hosted,  # noqa: PLC0414 - pytest fixture re-export
)
from tests.integration.test_hosted_permission_store import (
    native_pg as native_pg,  # noqa: PLC0414 - pytest fixture re-export
)

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


async def _private_manager(parent, root):
    parent.agent_id = parent.did
    parent.storage_path = str(root / "Parent" / "kestrel_prime.db")
    feature = SpawnFeature(parent)
    await feature.initialize()
    return feature._get_agent_manager()


async def test_standalone_spawn_child_initializes_security_and_reopens(
    hosted, tmp_path
):
    host, owner, child = hosted
    custody = ExecutionCustody(ProcessRuntimeExecutionFence(owner.agent_id))
    config = LocalAgentConfig(data_dir=tmp_path / "Child", port=8802)
    config.data_dir.mkdir()
    path = config.data_dir / "kestrel_prime.db"
    async with _bound_runtime(host, owner, custody) as parent:
        manager = await _private_manager(parent, tmp_path)
        for opening in range(2):
            scope = manager._execution_custody_for_agent(
                "Child", child.agent_id, config
            )
            async with _bound_runtime(host, child, scope) as runtime:
                runtime.isolated_runtime_hosted = True
                runtime.storage_path = str(path)
                security = SecurityFeature(runtime)
                await security.initialize()
                store = security.permission_store
                assert store.db_path == str(path)
                assert scope is not custody and scope.fence.agent_id == child.agent_id
                if opening == 0:
                    await store.set_permission(
                        "PhotoFeature", "share", PermissionLevel.DENY
                    )
                assert (
                    await store.get_permission("PhotoFeature", "share")
                    == PermissionLevel.DENY
                )
                retire_process_runtime_custody(scope)
                with pytest.raises(ExecutionAuthorityError):
                    await store.get_permission("PhotoFeature", "share")
                custody.require_work()
        retire_process_runtime_custody(custody)
        with pytest.raises(ExecutionAuthorityError):
            manager._execution_custody_for_agent("Child", child.agent_id, config)


@pytest.mark.parametrize("change", ["custody", "database", "backend", "did", "profile"])
async def test_standalone_manager_rejects_replaced_parent(hosted, tmp_path, change):
    host, owner, child = hosted
    custody = ExecutionCustody(ProcessRuntimeExecutionFence(owner.agent_id))
    config = LocalAgentConfig(data_dir=tmp_path / "Child", port=8802)
    async with _bound_runtime(host, owner, custody) as parent:
        manager = await _private_manager(parent, tmp_path)
        if change == "custody":
            parent._execution_custody = ExecutionCustody(
                ProcessRuntimeExecutionFence(owner.agent_id)
            )
        elif change == "database":
            parent._raw_storage = parent.storage = None
        elif change == "backend":
            parent._raw_storage.db.backend._execution_custody = None
        elif change == "did":
            parent.did = child.agent_id
        else:
            parent.storage_path = str(tmp_path / "other.db")
        with pytest.raises(ExecutionAuthorityError):
            manager._execution_custody_for_agent("Child", child.agent_id, config)


@pytest.mark.parametrize("tenant", [False, True])
async def test_hosted_parent_never_mints_standalone_spawn_authority(
    hosted, tmp_path, tenant
):
    host, owner, child = hosted
    custody = ExecutionCustody(_Fence(owner)) if tenant else None
    config = LocalAgentConfig(data_dir=tmp_path / "Child", port=8802)
    async with _bound_runtime(host, owner, custody) as parent:
        parent.isolated_runtime_hosted = True
        manager = await _private_manager(parent, tmp_path)
        scope = manager._execution_custody_for_agent("Child", child.agent_id, config)
        assert scope is None
        async with _bound_runtime(host, child, scope) as runtime:
            runtime.isolated_runtime_hosted = True
            runtime.storage_path = str(tmp_path / "wrong.db")
            with pytest.raises(ExecutionAuthorityError):
                await SecurityFeature(runtime).initialize()
            assert not (tmp_path / "wrong.db").exists()
