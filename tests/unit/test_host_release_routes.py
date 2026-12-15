"""The sovereign host door for delegated refund obligations (#4328).

A delegated refund obligation that core never retries (a hold, or the record
a refund the release gate held left behind) stays until an operator resolves
it. These tests drive those decisions through the HTTP routes, against a real
``AgentManager`` and its real durable obligation store. (Releasing an agent
whose storage close failed is #4328 PR-A2.)
"""

from __future__ import annotations

import json
from decimal import Decimal
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request

from kestrel_sovereign.api_errors import register_api_error_handlers
from kestrel_sovereign.auth import CallerContext
from kestrel_sovereign.endpoints.host_releases import router as host_releases_router
from kestrel_sovereign.multi_agent import agent_manager as agent_manager_module
from kestrel_sovereign.multi_agent.agent_manager import AgentManager
from kestrel_sovereign.multi_agent.agent_release import AgentReleaseHeld
from kestrel_sovereign.spawn.delegated_obligations import (
    _STORE_VERSION,
    STATE_OPEN,
)
from tests.unit.test_delegated_settlement import _CREDITOR, _held, _only_obligation

_ROUTES = (
    (
        "/api/host/delegated-obligations/resolve",
        {"allocation_id": "a", "creditor_agent_id": _CREDITOR, "reason": "reconciled"},
    ),
    (
        "/api/host/delegated-obligations/settle",
        {"creditor": "Creditor", "reason": "after a crash"},
    ),
)


def _host_app(manager) -> FastAPI:
    app = FastAPI()
    register_api_error_handlers(app)
    app.include_router(host_releases_router)
    app.state.agent_manager = manager
    app.state.caller = CallerContext.sovereign(identity="sovereign-key")

    @app.middleware("http")
    async def bind_caller(request: Request, call_next):
        request.state.caller = request.app.state.caller
        return await call_next(request)

    return app


def _client(app: FastAPI) -> httpx.AsyncClient:
    # In-process, on the test's own event loop: a release the route arms
    # runs on the loop the test then waits on.
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://host.test",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body"), _ROUTES)
async def test_every_route_is_sovereign_only(tmp_path, path, body):
    manager = AgentManager(base_data_dir=tmp_path)
    app = _host_app(manager)
    app.state.caller = CallerContext.authenticated("operator@example.test")
    async with _client(app) as client:
        denied = await client.post(path, json=body)
    assert denied.status_code == 403, denied.text
    assert denied.json()["error"]["code"] == "sovereign_authority_required"


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "body"), _ROUTES)
async def test_every_route_refuses_without_a_fleet_manager(path, body):
    async with _client(_host_app(None)) as client:
        refused = await client.post(path, json=body)
    assert refused.status_code == 503, refused.text
    assert refused.json()["error"]["code"] == "agent_manager_unavailable"


@pytest.mark.asyncio
async def test_an_operator_resolves_the_record_a_held_refund_left_after_a_restart(
    tmp_path,
):
    """A refund the release gate held leaves an ``open`` record with no
    amount (the gate's hold is not a settlement reason, ct-4328-3 (6)). After
    a restart nothing can settle it, and it keeps the creditor from being
    removed (C2). Once the operator has reconciled the creditor wallet,
    resolving it through the route drops it, and the creditor may go."""
    from kestrel_sovereign.server import _agent_release_health_check

    manager, wallet, delegated = await _held(tmp_path)
    manager._record_held_refund_obligation(
        "Debtor", manager._child_budgets["Debtor"],
        AgentReleaseHeld("Debtor", "delegated_refund", "storage_retiring"),
    )
    # While this process still owns the debtor's hold, the record is a live
    # deferral: reported, but not held for an operator.
    assert manager.agent_release_health()["stranded_deferred_obligations"] == []
    assert _agent_release_health_check(manager)["status"] == "warn"

    # A restarted host: the in-memory hold is gone, the record is not.
    restarted = AgentManager(base_data_dir=tmp_path)
    restarted._agents["Creditor"] = SimpleNamespace(agent_id=_CREDITOR, wallet=wallet)
    restarted._agent_names[_CREDITOR] = "Creditor"
    record = _only_obligation(restarted)
    assert (record.state, record.reason, record.amount) == (STATE_OPEN, None, None)
    assert (await restarted.settle_open_delegated_obligations("Creditor")).routed() == []
    with pytest.raises(ValueError, match="unsettled delegated refund"):
        restarted._refuse_creditor_with_open_obligations("Creditor", _CREDITOR)
    # Nothing in core will settle it now, so health names it as held for an
    # operator rather than as a deferral that resolves itself.
    key = {
        "allocation_id": record.allocation_id,
        "creditor_agent_id": record.creditor_agent_id,
    }
    assert restarted.agent_release_health()["stranded_deferred_obligations"] == [
        {**key, "debtor_name": "Debtor"},
    ]
    assert _agent_release_health_check(restarted)["status"] == "fail"

    async with _client(_host_app(restarted)) as client:
        resolved = await client.post(
            "/api/host/delegated-obligations/resolve",
            json={**key, "reason": "allocation released in the creditor wallet by hand"},
        )
        assert resolved.status_code == 200, resolved.text
        assert resolved.json() == {**key, "resolved": True}
        again = await client.post(
            "/api/host/delegated-obligations/resolve",
            json={**key, "reason": "again"},
        )
    assert again.status_code == 404, again.text
    assert again.json()["error"]["code"] == "delegated_obligation_not_found"
    assert restarted._delegated_obligations().obligations() == []
    assert restarted.agent_release_health()["stranded_deferred_obligations"] == []
    assert _agent_release_health_check(restarted)["status"] == "pass"
    restarted._refuse_creditor_with_open_obligations("Creditor", _CREDITOR)
    assert wallet.release_calls == [], "resolving never pays"


def _write_obligations(base, records) -> None:
    path = base / "agent_data" / ".kestrel-delegated-obligations.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        {"version": _STORE_VERSION, "obligations": records, "passes": []}
    ))


_MALFORMED_RECORDS = {
    "unknown-state": {"state": "settled"},
    "empty-allocation": {"allocation_id": ""},
    "unknown-field": {"surprise": True},
    # ct-4328-3 (6): a reason or source outside the closed sets is a defect.
    "unknown-reason": {
        "state": "deferred", "reason": "release_rejected",
        "first_deferred_at": "2026-12-01T00:00:00+00:00",
    },
    "unknown-source": {
        "state": "deferred", "reason": "operator_conflict_hold",
        "source": "creditor_unavailable",
        "first_deferred_at": "2026-12-01T00:00:00+00:00",
    },
    "reason-on-open": {"reason": "requires_wallet_zero_close"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("malformation", sorted(_MALFORMED_RECORDS))
async def test_a_malformed_obligation_record_reads_as_an_unreadable_store(
    tmp_path, malformation,
):
    """A record that parses as JSON but is not a valid obligation (an unknown
    state, an empty key, an unknown field) is as unreadable as a corrupt file
    for every reader: health reports it as held for an operator, and both
    routes that read the store answer 503, never a 500 or "creditor not
    live"."""
    from kestrel_sovereign.server import _agent_release_health_check

    record = {
        "allocation_id": "a1",
        "creditor_agent_id": _CREDITOR,
        "creditor_did": _CREDITOR,
        "creditor_name": "Creditor",
        "debtor_name": "Debtor",
        "debtor_did": "did:test:debtor",
        "allocation_amount": "20",
        "currency": "FIL",
        "state": STATE_OPEN,
        "amount": "20",
        **_MALFORMED_RECORDS[malformation],
    }
    _write_obligations(tmp_path, [record])
    manager = AgentManager(base_data_dir=tmp_path)
    manager._agents["Creditor"] = SimpleNamespace(agent_id=_CREDITOR, wallet=object())
    manager._agent_names[_CREDITOR] = "Creditor"

    check = _agent_release_health_check(manager)
    assert check["status"] == "fail", check
    assert "malformed" in check["details"]["delegated_refund_obligations"]["error"]

    async with _client(_host_app(manager)) as client:
        settle = await client.post(
            "/api/host/delegated-obligations/settle",
            json={"creditor": "Creditor", "reason": "after a crash"},
        )
        resolve = await client.post(
            "/api/host/delegated-obligations/resolve",
            json={
                "allocation_id": "a1", "creditor_agent_id": _CREDITOR,
                "reason": "reconciled",
            },
        )
    for answer in (settle, resolve):
        assert answer.status_code == 503, answer.text
        assert answer.json()["error"]["code"] == "delegated_obligations_unavailable"


class _Crash(BaseException):
    """The process dying at a chosen point."""


@pytest.mark.asyncio
async def test_an_operator_retries_an_open_obligation_once_after_a_crash(
    tmp_path, monkeypatch,
):
    """A crash between the obligation's commit and the first refund call
    leaves it ``open``. The route's retry asks the wallet's status first and
    pays it once; a creditor that is not live is refused, never paid
    elsewhere."""
    manager, wallet, _delegated = await _held(tmp_path)

    async def crash(*_args, **_kwargs):
        raise _Crash()

    monkeypatch.setattr(agent_manager_module, "settle_delegated_allocation", crash)
    with pytest.raises(_Crash):
        await manager._release_child_budget("Debtor")
    monkeypatch.undo()
    assert _only_obligation(manager).state == STATE_OPEN

    restarted = AgentManager(base_data_dir=tmp_path)
    async with _client(_host_app(restarted)) as client:
        not_live = await client.post(
            "/api/host/delegated-obligations/settle",
            json={"creditor": "Creditor", "reason": "after a crash"},
        )
        assert not_live.status_code == 409, not_live.text
        assert not_live.json()["error"]["code"] == "delegated_creditor_not_live"
        assert wallet.release_calls == [] and wallet.credits == []

        restarted._agents["Creditor"] = SimpleNamespace(
            agent_id=_CREDITOR, wallet=wallet,
        )
        restarted._agent_names[_CREDITOR] = "Creditor"
        settled = await client.post(
            "/api/host/delegated-obligations/settle",
            json={"creditor": "Creditor", "reason": "after a crash"},
        )
    assert settled.status_code == 200, settled.text
    answer = settled.json()
    assert answer["settlements"] == [
        {
            "allocation_id": _delegated.allocation.allocation_id,
            "creditor_agent_id": _CREDITOR,
            "outcome": "settled", "reason": None, "source": None, "detail": "",
            "skipped_because": None,
        },
    ]
    assert answer["pass"]["trigger"] == "operator"
    assert (answer["pass"]["obligations"], answer["pass"]["read_unavailable"]) == (1, 0)
    # The route reports the pass the store logged: one source of truth.
    [logged] = restarted.delegated_obligation_report()["passes"]
    assert logged["pass_id"] == answer["pass"]["pass_id"]
    assert wallet.credits == [Decimal("20")]
    assert restarted._delegated_obligations().obligations() == []


def test_the_server_mounts_the_operator_routes():
    """The host app serves these routes: an operator has no other door."""
    from kestrel_sovereign import server

    # Resolved through the app's own router, nested included routers too.
    assert server.app.url_path_for(
        "resolve_delegated_obligation",
    ) == "/api/host/delegated-obligations/resolve"
    assert server.app.url_path_for(
        "settle_open_delegated_obligations",
    ) == "/api/host/delegated-obligations/settle"
