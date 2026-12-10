"""The release gate of #4328 PR-A1, on every irreversible release.

An agent's storage close can overrun and leave its worker in the native close
(#4000). Until that storage lets go, nothing irreversible is released for the
agent: its delegated refund, its runtime offboarding, the end of its
quarantine reservation, reopening its databases (the same name admitted
again), or a new host lifespan. A refused release is recorded held, counted by
reason, and nothing runs it automatically: PR-A1 has no deferred runner
(rv-4328-18). A later attempt asks again.

The real-close tests hold a booted agent's primary native close on its worker
(``tests.unit.test_host_shutdown_budget``), so the gate reads the live
``connection_retirement_pending`` of a real SQLite database. The dual-backend
test reads it from real SQLite and PostgreSQL databases.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import logging
import os
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI

import kestrel_sovereign.storage.db.sqlite as sqlite_backend_module
from kestrel_sovereign import server
from kestrel_sovereign.features.isolated_runtime import RuntimeNamespaceCleanupOutcome
from kestrel_sovereign.hold import enforcement
from kestrel_sovereign.multi_agent import agent_manager as agent_manager_module
from kestrel_sovereign.multi_agent.agent_manager import (
    AgentManager,
    RuntimeOffboardingRetainedError,
)
from kestrel_sovereign.multi_agent.agent_release import (
    NOT_YET_RELEASED,
    RELEASE_DELEGATED_REFUND,
    RELEASE_KINDS,
    RELEASE_QUARANTINE,
    RELEASE_REOPEN,
    RELEASE_RUNTIME_OFFBOARDING,
    AgentReleaseAdmitted,
    AgentReleaseHeld,
    AgentResourceReleases,
)
from kestrel_sovereign.spawn.delegated_obligations import STATE_OPEN
from kestrel_sovereign.spawn.delegated_wallet import (
    REFUSAL_STANDALONE_BUDGETED_SPAWN,
    BudgetAllocation,
    DelegatedSettlementRefused,
    DelegatedWallet,
)
from kestrel_sovereign.spawn.mandate import SpawnMandate
from kestrel_sovereign.storage.retirement import (
    HOLD_SHUTDOWN_RUNNING,
    HOLD_STORAGE_RETIRING,
    HOLD_STORAGE_UNCONFIRMED,
    StorageRetirementHandle,
)
from tests.shared.booted_agent import booted_agent
from tests.unit.test_host_shutdown_budget import (
    _first_teardown_leaving_a_held_storage_close_retained,
    _join_the_released_worker,
)
from tests.utils.settlement_wallet import SettlementWallet
from tests.utils.virtual_clock import await_within_hang_guard

_CREDITOR = "did:test:gate-creditor"


class _Database:
    """A primary database that answers only ``connection_retirement_pending``."""

    def __init__(self, pending):
        self.connection_retirement_pending = pending


def _gate(name: str, pending) -> AgentResourceReleases:
    releases = AgentResourceReleases()
    releases.retain(name, StorageRetirementHandle(_Database(pending)))
    return releases


# ---------------------------------------------------------------------------
# The gate itself
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", RELEASE_KINDS)
@pytest.mark.parametrize(
    ("pending", "reason"),
    [(True, HOLD_STORAGE_RETIRING), (None, HOLD_STORAGE_UNCONFIRMED)],
)
def test_every_release_is_held_while_storage_has_not_let_go(kind, pending, reason):
    """Each of the four releases is refused while the primary database does
    not say its connections retired: recorded held, counted by reason, and
    admitted (its hold cleared) once the storage has let go."""
    database = _Database(pending)
    releases = AgentResourceReleases()
    releases.retain("Child", StorageRetirementHandle(database))

    held = releases.release_agent_resources("child", kind)
    assert held == AgentReleaseHeld(agent_name="child", kind=kind, reason=reason)
    assert releases.held_release("CHILD", kind) == held
    assert releases.held_counts()[reason] == 1
    assert releases.report()["held_releases"] == [
        {"agent_name": "child", "kind": kind, "reason": reason},
    ]
    assert releases.reserves("Child")

    database.connection_retirement_pending = False
    admitted = releases.release_agent_resources("Child", kind)
    assert admitted == AgentReleaseAdmitted(agent_name="Child", kind=kind)
    assert releases.held_release("Child", kind) is None
    assert sum(releases.held_counts().values()) == 0
    assert not releases.reserves("Child")


@pytest.mark.asyncio
async def test_a_running_shutdown_holds_whatever_the_database_says():
    """The shutdown that closes the storage holds it until that shutdown ends,
    even while the database has not yet started retiring anything."""
    stopping = asyncio.get_running_loop().create_future()
    releases = AgentResourceReleases()
    releases.retain(
        "Child", StorageRetirementHandle(_Database(False), shutdown=stopping),
    )
    held = releases.release_agent_resources("Child", RELEASE_DELEGATED_REFUND)
    assert isinstance(held, AgentReleaseHeld) and held.reason == HOLD_SHUTDOWN_RUNNING
    stopping.set_result(None)
    assert isinstance(
        releases.release_agent_resources("Child", RELEASE_DELEGATED_REFUND),
        AgentReleaseAdmitted,
    )


def test_a_reopen_ends_the_quarantine_reservation_hold():
    database = _Database(True)
    releases = AgentResourceReleases()
    releases.retain("Child", StorageRetirementHandle(database))
    releases.release_agent_resources("Child", RELEASE_QUARANTINE)
    releases.release_agent_resources("Child", RELEASE_REOPEN)
    assert {held.kind for held in releases.held()} == {RELEASE_QUARANTINE, RELEASE_REOPEN}
    database.connection_retirement_pending = False
    releases.release_agent_resources("Child", RELEASE_REOPEN)
    assert releases.held() == []


def test_a_new_lifespan_keys_only_on_live_facts():
    """rv-4328-18 B2: a held release is history, never a reason to refuse a
    new lifespan; storage that has not let go is."""
    database = _Database(True)
    releases = AgentResourceReleases()
    releases.retain("Child", StorageRetirementHandle(database))
    releases.release_agent_resources("Child", RELEASE_DELEGATED_REFUND)
    assert releases.pending, "storage that has not let go refuses a new lifespan"

    database.connection_retirement_pending = False
    assert releases.held(), "the hold stays recorded"
    assert not releases.pending, "a held release alone never refuses one"


def test_condition_7_the_in_flight_marker_refuses_a_new_lifespan_while_set():
    """PR-A1's meaning of B2's ``taken``: a release the gate admitted whose
    irreversible work has not finished. It counts in ``pending`` until its
    body exits, however it exits; a held release is never in flight."""
    releases = AgentResourceReleases()
    with releases.releasing("Child", RELEASE_DELEGATED_REFUND) as outcome:
        assert isinstance(outcome, AgentReleaseAdmitted)
        assert releases.in_flight() == [("Child", RELEASE_DELEGATED_REFUND)]
        assert releases.pending
    assert releases.in_flight() == [] and not releases.pending

    with pytest.raises(RuntimeError):
        with releases.releasing("Child", RELEASE_RUNTIME_OFFBOARDING):
            assert releases.pending
            raise RuntimeError("the removal failed")
    assert not releases.pending

    held_gate = _gate("Child", True)
    with held_gate.releasing("Child", RELEASE_DELEGATED_REFUND) as outcome:
        assert isinstance(outcome, AgentReleaseHeld)
        assert held_gate.in_flight() == []


def test_condition_7_a_manager_with_a_release_in_flight_refuses_a_new_lifespan(tmp_path):
    """The server keeps a manager only on the live facts and lets it go as
    soon as neither holds; a held release never keeps it."""
    manager = AgentManager(base_data_dir=tmp_path)
    app = FastAPI()
    with manager._releases().releasing("Child", RELEASE_DELEGATED_REFUND):
        assert server._retain_releasing_agent_manager(app, manager)
        with pytest.raises(RuntimeError, match="must retire before restart"):
            server._require_retired_server_resources(app)
    # The release finished: the next start lets the manager go.
    server._require_retired_server_resources(app)
    assert app.state.agent_managers_releasing == []

    # A held release with storage that has since let go keeps nothing.
    database = _Database(True)
    manager._releases().retain("Other", StorageRetirementHandle(database))
    manager._releases().release_agent_resources("Other", RELEASE_DELEGATED_REFUND)
    database.connection_retirement_pending = False
    assert manager._releases().held()
    assert not server._retain_releasing_agent_manager(app, manager)
    server._require_retired_server_resources(app)


def test_no_irreversible_release_skips_the_gate():
    """Every refund and runtime removal in the manager is reached only
    through the gate: the one refund body and the one removal body each ask
    ``releasing`` before doing anything irreversible."""
    source = inspect.getsource(AgentManager)
    tree = ast.parse("class _M:\n" + "\n".join(
        "    " + line if line else line for line in source.splitlines()[1:]
    ))
    gated = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            gated[node.name] = "releasing" in ast.unparse(node)
    assert gated["_release_child_budget"]
    assert gated["_gated_runtime_namespace_removal"]
    # The filesystem removals are called only from the gated removal body.
    callers = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any(
            isinstance(sub, ast.Call)
            and "_gated_runtime_namespace_removal" in ast.unparse(sub.func)
            for sub in ast.walk(node)
        )
    }
    assert callers == {
        "_offboard_agent_runtime_namespace",
        "_start_agent_runtime_offboarding",
        "_start_agent_runtime_offboarding_identity",
        "cleanup_and_retire",
    }
    removal_calls = [
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) in {"asyncio.to_thread", "functools.partial"}
        and any(
            name in ast.unparse(node)
            for name in ("remove_agent_runtime_namespace", "remove_runtime_namespace")
        )
    ]
    assert removal_calls and all(call.startswith("functools.partial") for call in removal_calls)


@pytest.mark.asyncio
async def test_case_4_a_retried_delete_while_storage_retires_is_a_controlled_409(tmp_path):
    """A retried DELETE for a stopped agent whose storage has not let go is
    refused with a controlled 409 (``remove_agent``'s ValueError), not a 500,
    and refunds nothing; once the storage has let go the retry proceeds."""
    import httpx
    from fastapi import Request

    from kestrel_sovereign.auth import AuthMethod, CallerContext
    from kestrel_sovereign.endpoints.models import router

    manager = AgentManager(base_data_dir=tmp_path)
    database = _Database(True)
    manager._releases().retain("Stopped", StorageRetirementHandle(database))
    wallet = SettlementWallet(agent_id=_CREDITOR, initial_balance=Decimal("0"))
    delegated = DelegatedWallet(
        SettlementWallet(agent_id="did:test:stopped", initial_balance=Decimal("0")),
        BudgetAllocation(child_did="did:test:stopped", parent_did=_CREDITOR, amount=Decimal("4")),
    )
    manager._child_budgets["Stopped"] = (delegated, wallet)

    app = FastAPI()
    app.state.agent_manager = manager
    app.state.agent = None

    @app.middleware("http")
    async def sovereign(request: Request, call_next):
        request.state.caller = CallerContext.sovereign(AuthMethod.API_KEY)
        return await call_next(request)

    app.include_router(router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://host.test",
    ) as client:
        refused = await client.delete("/api/agents/Stopped")
    assert refused.status_code == 409, refused.text
    assert "not yet released" in refused.text
    assert wallet.release_calls == [] and "Stopped" in manager._child_budgets

    database.connection_retirement_pending = False
    # No live creditor: the refund's obligation is committed and left open
    # for a later pass, never paid elsewhere; the removal completes.
    assert await manager.remove_agent("Stopped") is True
    assert wallet.release_calls == []
    [pointer] = manager._delegated_obligations().obligations()
    assert pointer.amount == "4"


# ---------------------------------------------------------------------------
# The gate on real databases (SQLite and PostgreSQL)
# ---------------------------------------------------------------------------


async def _open_database(backend: str, tmp_path: Path):
    from kestrel_sovereign.storage.async_database import AsyncDatabase

    if backend == "sqlite":
        from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

        native = SQLiteBackend(str(tmp_path / "gate.db"))
    else:
        url = os.environ.get("TEST_POSTGRES_URL")
        if not url:
            pytest.skip("TEST_POSTGRES_URL required")
        from kestrel_sovereign.storage.db.postgres import PostgresBackend

        native = PostgresBackend(dsn=url, min_pool_size=0, max_pool_size=1)
    await native.connect()
    return AsyncDatabase(native)


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
async def test_the_gate_reads_a_real_database(backend, tmp_path):
    """The handle asks the real backend: held while the shutdown that closes
    it runs, admitted once the backend says its connections retired."""
    database = await _open_database(backend, tmp_path)
    releases = AgentResourceReleases()
    stopping = asyncio.get_running_loop().create_future()
    releases.retain("Child", StorageRetirementHandle(database, shutdown=stopping))
    try:
        held = releases.release_agent_resources("Child", RELEASE_DELEGATED_REFUND)
        assert isinstance(held, AgentReleaseHeld) and held.reason == HOLD_SHUTDOWN_RUNNING
        assert releases.pending
    finally:
        await database.close()
        stopping.set_result(None)
    assert database.connection_retirement_pending is False
    assert isinstance(
        releases.release_agent_resources("Child", RELEASE_DELEGATED_REFUND),
        AgentReleaseAdmitted,
    )
    assert not releases.pending


# ---------------------------------------------------------------------------
# A real held native close (SQLite)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _retiring_agent(tmp_path, monkeypatch, name: str):
    """A booted agent whose primary storage close overran with its worker
    still in the native close: ``connection_retirement_pending`` is True.

    Yields ``(agent, let_go)``; awaiting ``let_go()`` lets the worker retire.
    The booted agent's own final teardown raises the recorded overrun, as on
    main (#4000); that overrun alone is the expected outcome of leaving.
    """
    exit_failure = None
    body_completed = False
    try:
        async with booted_agent(
            tmp_path, name=name, provenance="test:agent_release_gate",
            features=set(),
        ) as agent:
            async with _first_teardown_leaving_a_held_storage_close_retained(
                agent, monkeypatch
            ) as held:
                held.step_may_finish.set()
                await await_within_hang_guard(
                    asyncio.wait({held.retained}),
                    step="the retained storage-close step",
                )
                assert held.worker.is_alive()
                assert agent._raw_storage.db.connection_retirement_pending is True

                async def let_go():
                    held.release.set()
                    await _join_the_released_worker(held.worker)
                    assert agent._raw_storage.db.connection_retirement_pending is False

                yield agent, let_go
                body_completed = True
    except sqlite_backend_module.SQLiteCloseOverrunError as error:
        exit_failure = error
    if not body_completed:
        raise AssertionError("the test body failed") from exit_failure
    assert exit_failure is None or sqlite_backend_module.is_close_overrun_report(
        exit_failure
    ), exit_failure


def _manager_retaining(tmp_path, name: str, agent) -> AgentManager:
    manager = AgentManager(base_data_dir=tmp_path / "host")
    manager._retain_agent_storage(name, agent)
    return manager


@pytest.mark.asyncio
async def test_condition_1_a_storage_close_overrun_makes_remove_agent_return_false(
    tmp_path, monkeypatch,
):
    """Main's fail-safe is kept (au-4328-19 condition 1): while the worker an
    overrunning close left running has not retired, the overrun is raised by
    the agent's shutdown, so ``remove_agent`` returns False and the agent
    stays in the manager. Nothing of it is released, and its retained
    storage handle keeps the name from reopening."""
    async with _retiring_agent(tmp_path, monkeypatch, "OverrunChild") as (agent, let_go):
        manager = AgentManager(base_data_dir=tmp_path / "host")
        manager._agents["OverrunChild"] = agent
        manager._agent_names[agent.agent_id] = "OverrunChild"

        assert await manager.remove_agent("OverrunChild") is False
        assert "OverrunChild" in manager._agents
        assert manager._releases().reserves("OverrunChild")
        assert manager.agent_releases_pending()
        await let_go()
        assert not manager.agent_releases_pending()


@pytest.mark.asyncio
async def test_a_refund_is_held_until_storage_lets_go_and_then_paid_once(
    tmp_path, monkeypatch,
):
    """Acceptance cases 1-2 on a real held close: no wallet call while the
    worker runs; the hold keeps the budget entry and commits the refund's
    durable pointer (``open``, no amount) for the named creditor. Nothing
    pays it automatically; a later release after the storage let go pays it
    once."""
    async with _retiring_agent(tmp_path, monkeypatch, "RefundChild") as (agent, let_go):
        manager = _manager_retaining(tmp_path, "RefundChild", agent)
        wallet = SettlementWallet(agent_id=_CREDITOR, initial_balance=Decimal("0"))
        manager._agents["Creditor"] = SimpleNamespace(agent_id=_CREDITOR, wallet=wallet)
        manager._agent_names[_CREDITOR] = "Creditor"
        delegated = DelegatedWallet(
            SettlementWallet(agent_id=agent.agent_id, initial_balance=Decimal("0")),
            BudgetAllocation(
                child_did=agent.agent_id, parent_did=_CREDITOR, amount=Decimal("6"),
            ),
        )
        wallet.seed_allocation(delegated.allocation.allocation_id, Decimal("6"))
        entry = (delegated, wallet)
        manager._child_budgets["RefundChild"] = entry

        await manager._release_child_budget("RefundChild")
        assert wallet.release_calls == [] and wallet.credits == []
        assert manager._child_budgets["RefundChild"] is entry
        held = manager._releases().held_release("RefundChild", RELEASE_DELEGATED_REFUND)
        assert held is not None and held.reason == HOLD_STORAGE_RETIRING
        [pointer] = manager._delegated_obligations().obligations()
        assert pointer.key == (delegated.allocation.allocation_id, _CREDITOR)
        assert pointer.state == STATE_OPEN and pointer.amount is None
        check = server._agent_release_health_check(manager)
        assert check["status"] == "warn"
        assert check["details"]["releases"]["held"][HOLD_STORAGE_RETIRING] == 1

        # A second attempt while the worker still runs is held again.
        await manager._release_child_budget("RefundChild")
        assert wallet.credits == []

        await let_go()
        await asyncio.sleep(0)
        assert wallet.credits == [], "nothing drains a hold automatically"
        await manager._release_child_budget("RefundChild")
        assert wallet.credits == [Decimal("6")]
        assert "RefundChild" not in manager._child_budgets
        assert manager._delegated_obligations().obligations() == []
        assert manager._releases().held() == []


@pytest.mark.asyncio
async def test_runtime_offboarding_is_held_until_storage_lets_go(tmp_path, monkeypatch):
    """Every runtime namespace removal asks the gate inside its own task:
    while the worker runs nothing is removed, the administrative wait reports
    cleanup pending (the existing custody error, a controlled 409 at DELETE),
    and the reaper path reports the hold rather than a failure."""
    removed = []

    def remove(agent):
        removed.append(agent)
        return RuntimeNamespaceCleanupOutcome.REMOVED

    monkeypatch.setattr(
        "kestrel_sovereign.features.isolated_runtime.remove_agent_runtime_namespace",
        remove,
    )
    async with _retiring_agent(tmp_path, monkeypatch, "OffboardChild") as (agent, let_go):
        manager = _manager_retaining(tmp_path, "OffboardChild", agent)

        record = manager._start_agent_runtime_offboarding(
            name="OffboardChild", agent=agent,
        )
        _cancelled, failure = await manager._finish_agent_runtime_offboarding(
            record, cancellation_already_observed=False,
        )
        assert isinstance(failure, RuntimeOffboardingRetainedError)
        assert failure.cleanup_pending
        assert isinstance(record.task.result(), AgentReleaseHeld)

        assert await manager._offboard_agent_runtime_namespace(
            agent, name="OffboardChild",
        ) == (False, None)
        assert removed == []
        held = manager._releases().held_release("OffboardChild", RELEASE_RUNTIME_OFFBOARDING)
        assert held is not None and held.reason == HOLD_STORAGE_RETIRING

        await let_go()
        assert await manager._offboard_agent_runtime_namespace(
            agent, name="OffboardChild",
        ) == (False, None)
        assert removed == [agent]
        assert manager._releases().held_release(
            "OffboardChild", RELEASE_RUNTIME_OFFBOARDING,
        ) is None


@pytest.mark.asyncio
async def test_quarantine_release_and_reopen_wait_for_storage(tmp_path, monkeypatch):
    """A quarantined shutdown that finishes while the worker runs does not
    end the name's reservation (its release is held and counted), and the
    same name cannot be admitted again, which would reopen its databases.
    Once the storage has let go the name is admitted and both holds clear."""
    async with _retiring_agent(tmp_path, monkeypatch, "QuarantineChild") as (agent, let_go):
        manager = _manager_retaining(tmp_path, "QuarantineChild", agent)
        finished = asyncio.get_running_loop().create_future()
        finished.set_result(None)
        manager._retain_quarantined_cleanup(
            name="QuarantineChild", agent_id=agent.agent_id, task=finished,
        )
        held = manager._releases().held_release("QuarantineChild", RELEASE_QUARANTINE)
        assert held is not None and held.reason == HOLD_STORAGE_RETIRING
        assert not manager._quarantined_cleanup_name_is_reserved("quarantinechild")

        with pytest.raises(RuntimeError, match="its storage has not let go"):
            await manager._admit_agent_operation("QuarantineChild", kind="load")

        await let_go()
        admission, owns = await manager._admit_agent_operation(
            "QuarantineChild", kind="load",
        )
        assert owns
        await manager._release_agent_operation(admission)
        assert manager._releases().held() == []


@pytest.mark.asyncio
async def test_a_new_lifespan_waits_for_storage_in_fleet_and_standalone(
    tmp_path, monkeypatch, caplog,
):
    """Acceptance case 6: the server keeps a fleet manager, or a standalone
    root's handle, while a stopped agent's storage has not let go, and
    refuses a new lifespan until it has. Standalone teardown reports what is
    not yet released, by reason, and exits cleanly."""
    caplog.set_level(logging.WARNING)
    async with _retiring_agent(tmp_path, monkeypatch, "LifespanChild") as (agent, let_go):
        fleet = FastAPI()
        manager = _manager_retaining(tmp_path, "LifespanChild", agent)
        assert server._retain_releasing_agent_manager(fleet, manager)
        with pytest.raises(RuntimeError, match="must retire before restart"):
            server._require_retired_server_resources(fleet)

        standalone = FastAPI()
        server._retain_standalone_agent_storage(standalone, "agent", agent)
        assert standalone.state.agent_resource_releases is not None
        with pytest.raises(RuntimeError, match="must retire before restart"):
            server._require_retired_server_resources(standalone)
        assert any(
            NOT_YET_RELEASED in record.getMessage()
            and HOLD_STORAGE_RETIRING in record.getMessage()
            for record in caplog.records
        )

        await let_go()
        server._require_retired_server_resources(fleet)
        server._require_retired_server_resources(standalone)
        assert fleet.state.agent_managers_releasing == []
        assert standalone.state.agent_resource_releases is None


@pytest.mark.asyncio
async def test_case_5_a_standalone_process_reports_not_yet_released_and_exits_cleanly(
    tmp_path, monkeypatch,
):
    """``kestrel shell`` and ``python -m kestrel_sovereign.main`` finish with
    ``complete_bound_agent_shutdown``. While the worker runs it does not
    raise the overrun: it returns the "not yet released" line, by reason,
    which they print before exiting. Once the storage has let go it returns
    nothing to report."""

    async def close_context(_context):
        return None

    monkeypatch.setattr(enforcement, "close_bound_host_context", close_context)
    async with _retiring_agent(tmp_path, monkeypatch, "StandaloneRoot") as (agent, let_go):
        reported = await enforcement.complete_bound_agent_shutdown(agent, object())
        assert reported is not None
        assert NOT_YET_RELEASED in reported and HOLD_STORAGE_RETIRING in reported
        await let_go()
        with pytest.raises(sqlite_backend_module.SQLiteCloseOverrunError):
            # Storage has let go: the recorded overrun is raised as on main.
            await enforcement.complete_bound_agent_shutdown(agent, object())

    for module in ("kestrel_sovereign/cli.py", "kestrel_sovereign/main.py"):
        text = Path(module).read_text(encoding="utf-8")
        assert "not_yet_released = await complete_bound_agent_shutdown(" in text
        assert "print(not_yet_released)" in text


# ---------------------------------------------------------------------------
# Standalone mode
# ---------------------------------------------------------------------------


def _budgeted_parent(tmp_path):
    from tests.unit.test_spawn_feature import _make_mock_agent

    parent = _make_mock_agent("did:test:standalone-root")
    parent.wallet = SettlementWallet(agent_id=parent.agent_id, initial_balance=Decimal("50"))
    parent._raw_storage = SimpleNamespace(backend_type="sqlite")
    mandate = SpawnMandate(
        parent_did=parent.agent_id, purpose="budgeted", budget_allocation=10,
        ttl_seconds=60,
    )
    return parent, mandate


def test_q1_a_standalone_spawn_tree_refuses_budgeted_spawns_by_name(tmp_path):
    """rv-4328-18 Q1: a standalone root's spawn manager refuses a budgeted
    spawn by name before anything is allocated; the same parent, wallet and
    mandate pass the precondition in a fleet manager."""
    parent, mandate = _budgeted_parent(tmp_path)
    standalone = AgentManager(base_data_dir=tmp_path / "s", standalone_spawn_tree=True)
    with pytest.raises(DelegatedSettlementRefused) as refused:
        standalone._validate_budget_precondition(parent, mandate)
    assert refused.value.reason == REFUSAL_STANDALONE_BUDGETED_SPAWN
    assert parent.wallet.release_calls == [] and parent.wallet.credits == []

    AgentManager(base_data_dir=tmp_path / "f")._validate_budget_precondition(
        parent, mandate,
    )
    # An unbudgeted spawn is untouched.
    standalone._validate_budget_precondition(
        parent, SpawnMandate(parent_did=parent.agent_id, purpose="unbudgeted"),
    )


def test_q1_the_spawn_feature_builds_its_standalone_manager_as_a_standalone_tree(
    tmp_path,
):
    from kestrel_sovereign.features.spawn.feature import SpawnFeature
    from tests.unit.test_spawn_feature import _make_mock_agent

    parent = _make_mock_agent()
    parent._agent_manager = None
    parent.agent_manager = None
    parent.storage_path = str(tmp_path / "root" / "kestrel_prime.db")
    feature = SpawnFeature(parent)
    feature._agent_manager = None
    feature._child_results = {}
    feature._child_tasks = {}
    feature._lifecycle = None
    manager = feature._get_agent_manager()
    assert manager._standalone_spawn_tree is True
    assert feature.standalone_spawn_manager() is manager


def test_the_standalone_teardown_keeps_its_spawn_manager_while_a_descendant_retires(
    tmp_path,
):
    """The gate applies in a standalone root's spawn tree as in a fleet: its
    manager is kept, and a new lifespan refused, while a stopped
    descendant's storage has not let go."""
    database = _Database(True)
    manager = AgentManager(base_data_dir=tmp_path, standalone_spawn_tree=True)
    manager._releases().retain("Descendant", StorageRetirementHandle(database))
    root = SimpleNamespace(
        get_feature=lambda name: SimpleNamespace(standalone_spawn_manager=lambda: manager)
        if name == "SpawnFeature" else None,
    )
    app = FastAPI()
    server._retain_standalone_spawn_manager(app, root)
    assert app.state.agent_managers_releasing == [manager]
    with pytest.raises(RuntimeError, match="must retire before restart"):
        server._require_retired_server_resources(app)
    database.connection_retirement_pending = False
    server._require_retired_server_resources(app)
    assert app.state.agent_managers_releasing == []


def test_module_has_no_runner():
    """PR-A1 has no deferred runner: the gate starts no task and the module
    imports nothing that could (rv-4328-18; the runner is PR-A2)."""
    from kestrel_sovereign.multi_agent import agent_release

    source = inspect.getsource(agent_release)
    assert "create_task" not in source and "asyncio" not in source
    assert agent_manager_module.AgentResourceReleases is AgentResourceReleases
