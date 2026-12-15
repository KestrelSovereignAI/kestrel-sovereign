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
_REPO = Path(__file__).resolve().parents[2]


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


def test_retaining_a_handle_drops_the_handles_that_have_let_go():
    """A handle is pruned when the next one is retained, not only when read:
    a long-running fleet that removes many agents keeps no database of an
    agent whose storage has let go."""
    import gc
    import weakref

    releases = AgentResourceReleases()
    database = _Database(False)
    let_go = weakref.ref(database)
    releases.retain("First", StorageRetirementHandle(database))
    del database
    retiring = _Database(True)
    releases.retain("Second", StorageRetirementHandle(retiring))
    gc.collect()
    assert let_go() is None, "the store kept a database that had let go"
    assert releases.retiring() == {"Second": HOLD_STORAGE_RETIRING}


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


async def _spawned_budgeted_child(tmp_path):
    """A fleet manager with a published parent and a budgeted child it spawned.

    The real ``spawn_agent`` reserves the delegated hold from the parent's
    declaring wallet and commits the signed mandate; the child's storage is
    a retained handle the test controls.
    """
    from unittest.mock import AsyncMock

    from kestrel_sovereign.inception_service import generate_secp256k1_keypair
    from tests.unit.test_spawn_budget_enforcement import (
        _mgr_with_mock_child,
        _register_spawn_parent,
    )

    parent = SimpleNamespace(
        _private_key=generate_secp256k1_keypair()[0], identity=None,
        agent_id="did:test:fleet-parent", features={},
        wallet=SettlementWallet(agent_id="did:test:fleet-parent", initial_balance=Decimal("100")),
        _raw_storage=SimpleNamespace(backend_type="sqlite"), shutdown=AsyncMock(),
    )
    child = SimpleNamespace(agent_id="did:test:fleet-child", wallet=None, wallet_agent=None)
    manager = _mgr_with_mock_child(child, base_data_dir=tmp_path)
    _register_spawn_parent(manager, parent)
    await manager.spawn_agent(
        "Kid", parent,
        SpawnMandate(
            parent_did=parent.agent_id, purpose="held refund",
            budget_allocation=Decimal("30"),
        ),
    )
    assert parent.wallet.get_balance() == Decimal("70")
    database = _Database(True)
    manager._releases().retain("Kid", StorageRetirementHandle(database))
    return manager, parent, database


@pytest.mark.asyncio
async def test_a_fleet_shutdown_stops_the_creditor_of_a_held_refund_and_admits_the_next_lifespan(
    tmp_path, monkeypatch, caplog,
):
    """B2 across the fleet teardown: a child's refund the gate held is a
    durable obligation owed to its parent. The terminal sweep stops that
    parent anyway (it is owed the refund, C2, and its child still holds the
    budget, C4), the teardown does not fail, and the obligation carries into
    the next lifespan, which is admitted once the child's storage lets go.
    Nothing is paid while the storage has not let go, and nothing into a
    stopped creditor."""

    async def noop(_app, **_finite_collectors):
        return None

    monkeypatch.setattr(server, "_shutdown_host_scheduler", noop)
    monkeypatch.setattr(server, "_shutdown_host_features", noop)
    monkeypatch.setattr(server, "_shutdown_phoenix", noop)
    caplog.set_level(logging.WARNING)
    manager, parent, database = await _spawned_budgeted_child(tmp_path)
    app = FastAPI()
    app.state.agent_manager = manager
    app.state.startup_cleanup_agent_manager = None
    app.state.agent = None

    cancelled, failure = await server._shutdown_server_resources(app)

    assert (cancelled, failure) == (False, None)
    assert app.state._lifespan_teardown_error is None
    parent.shutdown.assert_awaited()
    assert "Parent" not in manager._agents
    # Held, not paid: the child keeps its hold and its obligation is open,
    # owed to the stopped parent, with no amount fixed.
    assert parent.wallet.release_calls == [] and parent.wallet.credits == []
    held = manager._releases().held_release("Kid", RELEASE_DELEGATED_REFUND)
    assert held is not None and held.reason == HOLD_STORAGE_RETIRING
    [pointer] = manager._delegated_obligations().obligations()
    assert pointer.state == STATE_OPEN and pointer.amount is None
    assert pointer.creditor_did == parent.agent_id
    assert any(
        record.getMessage().startswith(f"Agent resources {NOT_YET_RELEASED}")
        and f"1 release(s) held ({HOLD_STORAGE_RETIRING}: 1)" in record.getMessage()
        for record in caplog.records
    ), "the teardown reports the held refund as not yet released"

    # The child's storage has not let go: the manager is kept and a new
    # lifespan refused. Once it has, the next lifespan is admitted, and the
    # held refund, a durable obligation, does not block it.
    assert app.state.agent_managers_releasing == [manager]
    with pytest.raises(RuntimeError, match="must retire before restart"):
        server._require_retired_server_resources(app)
    database.connection_retirement_pending = False
    server._require_retired_server_resources(app)
    assert app.state.agent_manager is None
    assert app.state.agent_managers_releasing == []
    assert manager._delegated_obligations().obligations() == [pointer]


@pytest.mark.asyncio
async def test_a_fleet_shutdown_with_an_operator_held_refund_leaves_no_teardown_error(
    tmp_path, monkeypatch, caplog,
):
    """B2 for a refund held for an operator: the child's storage has let go,
    so its refund runs, and its settlement ends in operator_conflict_hold
    (the status read raises the wallet's ledger-inconsistency error). Its
    committed obligation owns it, so the sweep stops the child and its
    parent, reports the refund not yet released, and records no failure: the
    teardown leaves no ``_lifespan_teardown_error`` and the next lifespan is
    admitted. A direct DELETE of such a child still raises it."""
    from kestrel_sovereign.spawn.delegated_obligations import (
        DEFER_OPERATOR_CONFLICT_HOLD,
        SOURCE_STATUS_READ_ERROR,
    )

    async def noop(_app, **_finite_collectors):
        return None

    monkeypatch.setattr(server, "_shutdown_host_scheduler", noop)
    monkeypatch.setattr(server, "_shutdown_host_features", noop)
    monkeypatch.setattr(server, "_shutdown_phoenix", noop)
    caplog.set_level(logging.WARNING)
    manager, parent, database = await _spawned_budgeted_child(tmp_path)
    database.connection_retirement_pending = False
    parent.wallet.ledger_inconsistent = True
    app = FastAPI()
    app.state.agent_manager = manager
    app.state.startup_cleanup_agent_manager = None
    app.state.agent = None

    cancelled, failure = await server._shutdown_server_resources(app)

    assert (cancelled, failure) == (False, None)
    assert app.state._lifespan_teardown_error is None
    assert "Kid" not in manager._agents and "Kid" not in manager._child_budgets
    parent.shutdown.assert_awaited()
    assert parent.wallet.credits == []
    [pointer] = manager._delegated_obligations().obligations()
    assert (pointer.reason, pointer.source) == (
        DEFER_OPERATOR_CONFLICT_HOLD, SOURCE_STATUS_READ_ERROR,
    )
    assert any(
        f"delegated refund is {NOT_YET_RELEASED}" in record.getMessage()
        and "'Kid'" in record.getMessage()
        for record in caplog.records
    ), "the sweep reports the operator-held refund as not yet released"
    server._require_retired_server_resources(app)
    assert app.state.agent_manager is None
    assert manager._delegated_obligations().obligations() == [pointer]


def test_only_a_refund_the_store_holds_for_an_operator_is_owed_not_failed(tmp_path):
    """The sweep's exemption reads the store now: a held refund whose
    obligation is not recorded as an operator hold, one mixed with any other
    failure, or one the store cannot be read for, is a failure."""
    from dataclasses import replace

    from kestrel_sovereign.spawn.delegated_obligations import (
        DEFER_OPERATOR_CONFLICT_HOLD,
        SOURCE_STATUS_READ_ERROR,
        STATE_DEFERRED,
        DelegatedObligationStoreError,
        DelegatedRefundHeld,
    )

    manager = AgentManager(base_data_dir=tmp_path)
    wallet = SettlementWallet(agent_id=_CREDITOR, initial_balance=Decimal("0"))
    delegated = DelegatedWallet(
        SettlementWallet(agent_id="did:test:debtor", initial_balance=Decimal("0")),
        BudgetAllocation(child_did="did:test:debtor", parent_did=_CREDITOR, amount=Decimal("4")),
    )
    hold = replace(
        manager._delegated_obligation_pointer("Debtor", delegated, wallet, amount=Decimal("4")),
        state=STATE_DEFERRED, reason=DEFER_OPERATOR_CONFLICT_HOLD,
        source=SOURCE_STATUS_READ_ERROR, first_deferred_at="2026-12-01T00:00:00+00:00",
    )
    held = DelegatedRefundHeld(hold)
    assert not manager._owed_to_an_operator_only(held), "not recorded"
    manager._delegated_obligations().record(hold)
    assert manager._owed_to_an_operator_only(held)
    assert manager._owed_to_an_operator_only(ExceptionGroup("owed", [held, held]))
    assert not manager._owed_to_an_operator_only(
        ExceptionGroup("mixed", [held, RuntimeError("the removal failed")])
    )

    class _Unreadable:
        def get(self, *_key):
            raise DelegatedObligationStoreError("unreadable")

    manager._delegated_obligation_store = _Unreadable()
    assert not manager._owed_to_an_operator_only(held)


@pytest.mark.asyncio
async def test_the_terminal_drain_does_not_fail_on_a_refund_an_operator_hold_owns(tmp_path):
    """A refund still in flight when the fleet's terminal drain joins it, and
    that ends in operator_conflict_hold, is owned by its obligation: the
    drain reports no failure for it and keeps no unsafe evidence."""
    from dataclasses import replace

    from kestrel_sovereign.spawn.delegated_obligations import (
        DEFER_OPERATOR_CONFLICT_HOLD,
        SOURCE_RELEASE_REJECTED,
        STATE_DEFERRED,
        DelegatedRefundHeld,
    )

    manager = AgentManager(base_data_dir=tmp_path)
    delegated = DelegatedWallet(
        SettlementWallet(agent_id="did:test:debtor", initial_balance=Decimal("0")),
        BudgetAllocation(child_did="did:test:debtor", parent_did=_CREDITOR, amount=Decimal("4")),
    )
    hold = replace(
        manager._delegated_obligation_pointer(
            "Debtor", delegated,
            SettlementWallet(agent_id=_CREDITOR, initial_balance=Decimal("0")),
            amount=Decimal("4"),
        ),
        state=STATE_DEFERRED, reason=DEFER_OPERATOR_CONFLICT_HOLD,
        source=SOURCE_RELEASE_REJECTED, first_deferred_at="2026-12-01T00:00:00+00:00",
    )
    manager._delegated_obligations().record(hold)

    async def refund_ending_in_an_operator_hold():
        await asyncio.sleep(0.01)
        raise DelegatedRefundHeld(hold)

    async with manager._lock:
        record = manager._start_child_budget_release(
            "Debtor", release_operation=refund_ending_in_an_operator_hold,
        )
    await manager.shutdown_all()

    assert record.task.done()
    assert manager.unsafe_removal_budget_release_failures() == {}


@pytest.mark.asyncio
async def test_a_direct_delete_still_raises_an_operator_held_refund(tmp_path, monkeypatch):
    """Only the fleet sweep treats an operator-held refund as owed: a DELETE
    of the child raises it to its caller, as before. It leaves no unsafe
    release evidence behind (its obligation is the evidence), so the fleet
    teardown that follows records no failure and the next lifespan starts."""
    from kestrel_sovereign.spawn.delegated_obligations import DelegatedRefundHeld

    async def noop(_app, **_finite_collectors):
        return None

    monkeypatch.setattr(server, "_shutdown_host_scheduler", noop)
    monkeypatch.setattr(server, "_shutdown_host_features", noop)
    monkeypatch.setattr(server, "_shutdown_phoenix", noop)
    manager, parent, database = await _spawned_budgeted_child(tmp_path)
    database.connection_retirement_pending = False
    parent.wallet.ledger_inconsistent = True
    with pytest.raises(DelegatedRefundHeld):
        await manager.remove_agent("Kid")
    assert manager.unsafe_removal_budget_release_failures() == {}

    app = FastAPI()
    app.state.agent_manager = manager
    app.state.startup_cleanup_agent_manager = None
    app.state.agent = None
    assert await server._shutdown_server_resources(app) == (False, None)
    assert app.state._lifespan_teardown_error is None
    server._require_retired_server_resources(app)


def _corrupt_obligation_store(manager: AgentManager) -> None:
    """Make ``manager``'s delegated obligation file unreadable."""
    store = manager._delegated_obligations()
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text("{not json", encoding="utf-8")


@pytest.mark.asyncio
async def test_a_fleet_shutdown_with_an_unreadable_obligation_store_still_stops_every_agent(
    tmp_path, monkeypatch, caplog,
):
    """An obligation store the fleet sweep cannot read does not refuse a
    stop: stopping an agent writes nothing to the store and no settlement
    pass runs once the sweep has started. A plain agent is stopped, the
    teardown leaves no ``_lifespan_teardown_error``, what it may be owed is
    reported not yet released, and the next lifespan is admitted. A direct
    DELETE still fails closed on the same store."""
    from unittest.mock import AsyncMock

    async def noop(_app, **_finite_collectors):
        return None

    monkeypatch.setattr(server, "_shutdown_host_scheduler", noop)
    monkeypatch.setattr(server, "_shutdown_host_features", noop)
    monkeypatch.setattr(server, "_shutdown_phoenix", noop)
    caplog.set_level(logging.WARNING)
    manager = AgentManager(base_data_dir=tmp_path)
    leaf = SimpleNamespace(
        agent_id="did:test:plain-leaf", features={}, wallet=None,
        _raw_storage=SimpleNamespace(backend_type="sqlite"), shutdown=AsyncMock(),
    )
    manager._agents["Leaf"] = leaf
    manager._agent_names[leaf.agent_id] = "Leaf"
    _corrupt_obligation_store(manager)

    with pytest.raises(ValueError, match="obligations cannot be read"):
        await manager.remove_agent("Leaf")
    leaf.shutdown.assert_not_awaited()

    app = FastAPI()
    app.state.agent_manager = manager
    app.state.startup_cleanup_agent_manager = None
    app.state.agent = None
    cancelled, failure = await server._shutdown_server_resources(app)

    assert (cancelled, failure) == (False, None)
    assert app.state._lifespan_teardown_error is None
    leaf.shutdown.assert_awaited()
    assert "Leaf" not in manager._agents
    assert any(
        "'Leaf'" in record.getMessage()
        and "cannot be read" in record.getMessage()
        and NOT_YET_RELEASED in record.getMessage()
        for record in caplog.records
    ), "the sweep reports what the stopped agent may be owed as not yet released"
    server._require_retired_server_resources(app)
    assert app.state.agent_manager is None


@pytest.mark.asyncio
async def test_in_the_fleet_sweep_an_unreadable_store_leaves_only_live_holds_keeping_a_parent(
    tmp_path,
):
    """With an unreadable store the sweep's checks keep only what is still
    live: a stopped child whose refund the gate held no longer keeps its
    parent live, as a budgeted descendant (C4), an owed creditor (C2) or a
    signed descendant; a child still holding its budget does, so leaf-first
    order is kept. Outside the sweep every check still fails closed."""
    manager, parent, _database = await _spawned_budgeted_child(tmp_path / "stopped")
    assert await manager.remove_agent("Kid") is True
    assert manager._stopped_with_held_refund("Kid")
    _corrupt_obligation_store(manager)

    assert manager._has_budgeted_descendants("Parent") is True
    with pytest.raises(ValueError, match="obligations cannot be read"):
        manager._refuse_creditor_with_open_obligations("Parent", parent.agent_id)
    assert manager._has_budgeted_descendants(
        "Parent", terminal_fleet_shutdown=True,
    ) is False
    manager._refuse_creditor_with_open_obligations(
        "Parent", parent.agent_id, terminal_fleet_shutdown=True,
    )
    async with manager._a2a_lifecycle_lock:
        assert await manager._has_authoritative_descendants_under_lease(
            "Parent", terminal_fleet_shutdown=True,
        ) is False

    live, _live_parent, _live_database = await _spawned_budgeted_child(tmp_path / "live")
    _corrupt_obligation_store(live)
    assert live._has_budgeted_descendants(
        "Parent", terminal_fleet_shutdown=True,
    ) is True


@pytest.mark.asyncio
async def test_the_standalone_teardown_keeps_the_roots_storage_and_spawn_tree_until_both_let_go(
    tmp_path, monkeypatch, caplog,
):
    """Acceptance case 6 through the server's own teardown phases, standalone:
    after the root stops, its storage handle and its Spawn feature's manager
    (holding a stopped descendant whose storage has not let go) are both kept,
    a new lifespan is refused until each has let go, and the teardown reports
    what is not yet released without failing."""

    async def noop(_app, **_finite_collectors):
        return None

    async def stopped(_agent, **_kwargs):
        return True

    monkeypatch.setattr(server, "_shutdown_host_scheduler", noop)
    monkeypatch.setattr(server, "_shutdown_host_features", noop)
    monkeypatch.setattr(server, "_shutdown_phoenix", noop)
    monkeypatch.setattr(server, "_shutdown_single_agent", stopped)
    caplog.set_level(logging.WARNING)
    tree = AgentManager(base_data_dir=tmp_path / "tree", standalone_spawn_tree=True)
    descendant_db = _Database(True)
    tree._releases().retain("Descendant", StorageRetirementHandle(descendant_db))
    root_db = _Database(True)
    spawn = SimpleNamespace(standalone_spawn_manager=lambda: tree)
    root = SimpleNamespace(
        _raw_storage=SimpleNamespace(db=root_db),
        get_feature=lambda name: spawn if name == "SpawnFeature" else None,
    )
    app = FastAPI()
    app.state.agent = root
    app.state.agent_manager = None
    app.state.startup_cleanup_agent_manager = None
    app.state.startup_cleanup_agent = None

    cancelled, failure = await server._shutdown_server_resources(app)

    assert (cancelled, failure) == (False, None)
    assert app.state.agent is None
    assert app.state.agent_resource_releases is not None
    assert app.state.agent_managers_releasing == [tree]
    assert any(
        record.getMessage().startswith(f"Agent resources {NOT_YET_RELEASED}")
        for record in caplog.records
    )
    with pytest.raises(RuntimeError, match="must retire before restart"):
        server._require_retired_server_resources(app)
    root_db.connection_retirement_pending = False
    with pytest.raises(RuntimeError, match="must retire before restart"):
        server._require_retired_server_resources(app)
    assert app.state.agent_resource_releases is None
    descendant_db.connection_retirement_pending = False
    server._require_retired_server_resources(app)
    assert app.state.agent_managers_releasing == []


@pytest.mark.asyncio
async def test_a_failed_fleet_startup_keeps_its_manager_while_a_stopped_agents_storage_retires(
    monkeypatch, tmp_path,
):
    """The startup rollback is one more door that drops a manager. A host
    whose scheduler fails to start rolls its loaded agents back; their
    storage has not let go yet, so the rollback is incomplete: the manager
    is kept off public routing for teardown, and the next lifespan is
    refused until that storage lets go, never on how the rollback ended."""
    from unittest.mock import AsyncMock

    from kestrel_sovereign import host_features as hf
    from kestrel_sovereign.a2a import did_registry
    from kestrel_sovereign.multi_agent import config as ma_config

    config_path = tmp_path / "multi_agent.toml"
    config_path.write_text("[host]\nport = 8888\n")
    fake_config = SimpleNamespace(
        host=SimpleNamespace(bind="127.0.0.1", port=8888), agents={},
    )
    stopped_storage = _Database(True)

    class _Manager:
        init_failures = []

        def __init__(self) -> None:
            self._agents = {"loaded": SimpleNamespace()}
            self.releases = AgentResourceReleases()

        def reconcile_spawn_authority_restart_roster(self, config):
            return config

        def set_created_agent_persistence_hook(self, _hook) -> None:
            return None

        def set_created_agent_registration_removal_hook(self, _hook) -> None:
            return None

        def bind_hold_store(self, _store) -> None:
            return None

        def set_agent_registration_hook(self, _hook) -> None:
            return None

        async def load_from_config(self, config, *, restart_roster_reconciled, before_initialize):
            before_initialize(tuple(config.agents))
            return 1

        def list_agents(self):
            return dict(self._agents)

        async def shutdown_all(self) -> None:
            for name in list(self._agents):
                self.releases.retain(name, StorageRetirementHandle(stopped_storage))
            self._agents.clear()

        def agent_releases_pending(self) -> bool:
            return self.releases.pending

        def agent_release_report(self):
            return self.releases.report()

    manager = _Manager()
    monkeypatch.setenv("KESTREL_MULTI_AGENT", "1")
    monkeypatch.setenv("KESTREL_API_KEY", "release-gate-test-key")
    monkeypatch.setenv("KESTREL_PHOENIX_ENABLED", "0")
    monkeypatch.setattr(server, "resolve_multi_agent_path", lambda _env: config_path)
    monkeypatch.setattr(ma_config.MultiAgentConfig, "load", lambda *_a, **_k: fake_config)
    monkeypatch.setattr(agent_manager_module, "AgentManager", lambda **_k: manager)
    monkeypatch.setattr(did_registry, "install_a2a_did_resolver", lambda *_a, **_k: None)
    monkeypatch.setattr(
        server, "_start_host_scheduler",
        AsyncMock(side_effect=RuntimeError("scheduler boot failed")),
    )
    monkeypatch.setattr(server, "_mount_feature_ui_assets", lambda _app: None)
    monkeypatch.setattr(server, "_mount_feature_routers", lambda _app: None)
    monkeypatch.setattr(server, "setup_tracing", lambda: None)
    monkeypatch.setattr(hf, "instantiate_host_features", lambda **_k: [])

    app = FastAPI()
    async with server.lifespan(app):
        assert "scheduler boot failed" in app.state.startup_error
        assert manager.list_agents() == {}
        assert app.state.agent_manager is None, "never the public routing manager"
        assert app.state.startup_cleanup_agent_manager is manager
        assert app.state.agent_managers_releasing == [manager]

    assert app.state._lifespan_teardown_error is None
    assert app.state.agent_managers_releasing == [manager]
    with pytest.raises(RuntimeError, match="must retire before restart"):
        server._require_retired_server_resources(app)
    stopped_storage.connection_retirement_pending = False
    server._require_retired_server_resources(app)
    assert app.state.startup_cleanup_agent_manager is None
    assert app.state.agent_managers_releasing == []


@pytest.mark.parametrize("unreleased", ["held_release", "open_obligation"])
def test_detailed_health_reports_what_the_fleet_has_not_released(tmp_path, unreleased):
    """``/health/detailed`` carries the fleet manager's release check: a
    release the gate held, or an unsettled delegated refund obligation,
    warns under ``agent_resource_releases`` and degrades the fleet."""
    from unittest.mock import MagicMock, patch

    from fastapi.testclient import TestClient

    from tests.unit.test_server_health import _make_health_agent

    releasing = AgentManager(base_data_dir=tmp_path)
    if unreleased == "held_release":
        releasing._releases().retain("Stopped", StorageRetirementHandle(_Database(True)))
        releasing._releases().release_agent_resources(
            "Stopped", RELEASE_RUNTIME_OFFBOARDING,
        )
    else:
        wallet = SettlementWallet(agent_id=_CREDITOR, initial_balance=Decimal("0"))
        delegated = DelegatedWallet(
            SettlementWallet(agent_id="did:test:debtor", initial_balance=Decimal("0")),
            BudgetAllocation(
                child_did="did:test:debtor", parent_did=_CREDITOR, amount=Decimal("4"),
            ),
        )
        releasing._delegated_obligations().record(
            releasing._delegated_obligation_pointer(
                "Debtor", delegated, wallet, amount=Decimal("4"),
            )
        )
    manager = MagicMock()
    manager.list_agents.return_value = {
        "Emma": _make_health_agent("healthy", checks=[{"name": "database", "status": "pass"}]),
    }
    manager.agent_release_health = releasing.agent_release_health

    @asynccontextmanager
    async def noop_lifespan(_app):
        yield

    app = server.app
    original = (
        app.router.lifespan_context,
        getattr(app.state, "agent", None),
        getattr(app.state, "agent_manager", None),
    )
    try:
        app.router.lifespan_context = noop_lifespan
        app.state.agent = None
        app.state.agent_manager = manager
        with patch.dict("os.environ", {"KESTREL_API_KEY": "test-key"}):
            with TestClient(app, client=("203.0.113.10", 55000)) as client:
                response = client.get("/health/detailed", headers={"X-API-Key": "test-key"})
    finally:
        app.router.lifespan_context, app.state.agent, app.state.agent_manager = original

    assert response.status_code == 200, response.text
    body = response.json()
    [check] = [c for c in body["checks"] if c["name"] == "agent_resource_releases"]
    assert check["status"] == "warn"
    if unreleased == "held_release":
        assert check["details"]["releases"]["held"][HOLD_STORAGE_RETIRING] == 1
    else:
        assert check["details"]["delegated_refund_obligations"]["open_obligations"] == 1
    assert body["agents"]["Emma"]["status"] == "healthy"
    assert body["status"] == "degraded"


@pytest.mark.asyncio
async def test_outside_the_fleet_sweep_an_owed_creditor_is_still_refused(tmp_path):
    """Only the terminal sweep stops an owed creditor: a direct removal of
    the same parent is still refused (C2), and the descendant whose refund
    was held still counts as budgeted (C4)."""
    manager, parent, _database = await _spawned_budgeted_child(tmp_path)
    assert await manager.remove_agent("Kid") is True
    assert manager._stopped_with_held_refund("Kid")
    assert manager._has_budgeted_descendants("Parent") is True
    assert manager._has_budgeted_descendants(
        "Parent", terminal_fleet_shutdown=True,
    ) is False
    with pytest.raises(ValueError, match="unsettled delegated refund"):
        await manager.remove_agent("Parent")
    parent.shutdown.assert_not_awaited()
    with pytest.raises(ValueError, match="non-destructive fleet shutdown"):
        await manager.remove_agent(
            "Parent", offboard_runtime=True, _terminal_fleet_shutdown=True,
        )


@pytest.mark.asyncio
async def test_in_the_fleet_sweep_only_a_durably_owed_stopped_child_lets_its_parent_stop(
    tmp_path,
):
    """The sweep's exemption is exact: a stopped child whose held refund has
    no recorded obligation still counts as budgeted (its debt would not
    survive the process), and a child whose quarantined shutdown still
    reserves its name still counts as a signed descendant, as on main."""
    manager, _parent, _database = await _spawned_budgeted_child(tmp_path)
    assert await manager.remove_agent("Kid") is True

    async def signed_descendant() -> bool:
        async with manager._a2a_lifecycle_lock:
            return await manager._has_authoritative_descendants_under_lease(
                "Parent", terminal_fleet_shutdown=True,
            )

    assert await signed_descendant() is False
    unfinished = asyncio.get_running_loop().create_future()
    manager._retain_quarantined_cleanup(
        name="Kid", agent_id="did:test:fleet-child", task=unfinished,
    )
    assert await signed_descendant() is True
    unfinished.cancel()

    [pointer] = manager._delegated_obligations().obligations()
    manager._delegated_obligations().settle(*pointer.key)
    assert manager._has_budgeted_descendants(
        "Parent", terminal_fleet_shutdown=True,
    ) is True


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
                # The first caller's own deadline ended its shutdown.
                assert isinstance(held.first.exception(), TimeoutError)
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
        text = (_REPO / module).read_text(encoding="utf-8")
        assert "not_yet_released = await complete_bound_agent_shutdown(" in text
        assert "print(not_yet_released)" in text


@pytest.mark.asyncio
async def test_case_5_the_standalone_report_counts_the_roots_spawn_tree(
    tmp_path, monkeypatch, caplog,
):
    """``complete_bound_agent_shutdown`` also counts what the root's own spawn
    tree has not released (``SpawnFeature.standalone_spawn_manager()``): a
    stopped descendant whose storage has not let go and a descendant release
    the gate held, as the server's standalone teardown does. It reports them
    even once the root's own storage has let go and its recorded overrun is
    raised as on main."""

    async def close_context(_context):
        return None

    monkeypatch.setattr(enforcement, "close_bound_host_context", close_context)
    caplog.set_level(logging.WARNING)
    tree = AgentManager(base_data_dir=tmp_path / "tree", standalone_spawn_tree=True)
    tree._releases().retain("Descendant", StorageRetirementHandle(_Database(True)))
    held = tree._releases().release_agent_resources(
        "Descendant", RELEASE_RUNTIME_OFFBOARDING,
    )
    assert isinstance(held, AgentReleaseHeld)
    async with _retiring_agent(tmp_path, monkeypatch, "TreeRoot") as (agent, let_go):
        get_feature = agent.get_feature
        spawn = SimpleNamespace(standalone_spawn_manager=lambda: tree)
        monkeypatch.setattr(
            agent, "get_feature",
            lambda name: spawn if name == "SpawnFeature" else get_feature(name),
        )
        reported = await enforcement.complete_bound_agent_shutdown(agent, object())
        assert reported is not None and NOT_YET_RELEASED in reported
        assert f"2 agent storage(s) still retiring ({HOLD_STORAGE_RETIRING}: 2)" in reported
        assert f"1 release(s) held ({HOLD_STORAGE_RETIRING}: 1)" in reported

        await let_go()
        caplog.clear()
        with pytest.raises(sqlite_backend_module.SQLiteCloseOverrunError):
            await enforcement.complete_bound_agent_shutdown(agent, object())
        [line] = [
            record.getMessage() for record in caplog.records
            if NOT_YET_RELEASED in record.getMessage()
        ]
        assert f"1 agent storage(s) still retiring ({HOLD_STORAGE_RETIRING}: 1)" in line
        assert f"1 release(s) held ({HOLD_STORAGE_RETIRING}: 1)" in line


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
