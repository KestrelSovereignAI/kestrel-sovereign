"""Root-absolute Phoenix chunk requests redirect into the /phoenix cookie scope.

Phoenix's Vite bundle resolves *dynamically imported* chunks from the
build-time base — root-absolute ``/assets/…`` — which lands outside the
``/phoenix`` embed-cookie scope and 401s (observed live: ``vendor-shiki``,
``rolldown-runtime``). The host answers with an unauthenticated 307 back under
``/phoenix`` where the authenticated proxy serves the real chunk.
"""

from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

import kestrel_sovereign.server as srv
from tests.shared.app_state import restored_app_state


class _FakeSupervisor:
    pass


@contextmanager
def _served_host(monkeypatch):
    """Serve the shared host app through its real lifespan, then put its state back.

    Without the restore, the lifespan's ``startup_error`` outlives this file and
    a later test that serves ``/health`` from the same app gets a 503 (#4297).
    """
    monkeypatch.setenv("KESTREL_API_KEY", "test-key-123")
    with restored_app_state(srv.app), TestClient(
        srv.app, raise_server_exceptions=False
    ) as c:
        yield c


@pytest.fixture()
def client(monkeypatch):
    with _served_host(monkeypatch) as c:
        yield c


def _identity_snapshot():
    return dict(srv.app.state._state)


def test_serving_the_host_leaves_its_app_state_as_it_found_it(monkeypatch):
    """Every key the real lifespan writes is gone again once the client exits (#4297)."""
    before = _identity_snapshot()
    with _served_host(monkeypatch):
        during = _identity_snapshot()
    after = _identity_snapshot()

    # Positive control: the lifespan really did write to the shared state.
    assert any(
        key not in before or during[key] is not before[key] for key in during
    )
    assert after.keys() == before.keys()
    assert all(after[key] is before[key] for key in before)


def test_assets_redirects_unauthenticated_into_phoenix_scope(client):
    srv.app.state.phoenix = _FakeSupervisor()
    try:
        r = client.get("/assets/vendor-shiki.js", follow_redirects=False)
        assert r.status_code == 307
        assert r.headers["location"] == "/phoenix/assets/vendor-shiki.js"
        # nested chunk paths survive verbatim
        r = client.get("/assets/a/b-c.js", follow_redirects=False)
        assert r.headers["location"] == "/phoenix/assets/a/b-c.js"
    finally:
        srv.app.state.phoenix = None


def test_assets_404_when_phoenix_not_supervised(client):
    srv.app.state.phoenix = None
    assert client.get("/assets/x.js", follow_redirects=False).status_code == 404


def test_assets_post_stays_protected(client):
    srv.app.state.phoenix = _FakeSupervisor()
    try:
        # only GET/HEAD are exempt; anything else hits auth (401), not the route
        assert client.post("/assets/x.js").status_code == 401
    finally:
        srv.app.state.phoenix = None
