"""Native manager construction and the real host's signal boot phase."""

import asyncio
import contextvars
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
import pytest_asyncio
from kestrel_sdk.native_a2a.helpers.proto_helpers import new_text_message
from kestrel_sdk.native_a2a.types import Role, SendMessageRequest

from kestrel_sovereign.a2a.did_registry import HostA2ADidResolver
from kestrel_sovereign.a2a.inbound_authorization import RecipientA2ASenderAuthorizer
from kestrel_sovereign.a2a.native_host import create_hosted_native_guard
from kestrel_sovereign.a2a.scope import NativeRecipientScope
from kestrel_sovereign.a2a.task_manager import TaskManager, create_task_manager
from kestrel_sovereign.execution_custody import ExecutionAuthorityError, is_execution_control_error
from kestrel_sovereign.storage.db.interface import QueryError, TransactionError
from tests.utils.native_a2a import signing_identity
from tests.utils.native_a2a_security import (
    EXTENSIONS,
    NOW,
    PRINCIPAL,
    SENDER,
    send,
    signed_context,
)


@pytest_asyncio.fixture
async def publication(hosted, hosted_recipient_signing, request):
    from kestrel_sdk.native_a2a.types import AgentSkill
    from fastapi import FastAPI

    from kestrel_sovereign.a2a.native_publication import (
        prepare_hosted_native_publication,
    )
    from kestrel_sovereign.identity.runtime_identity import AgentIdentity
    from kestrel_sovereign.kestrel_agent import KestrelAgent

    recipient = hosted.recipient
    pair, document = hosted_recipient_signing
    recipient.identity = AgentIdentity(
        hybrid_keypair=pair,
        new_did=document["id"],
        new_verification_methods=document["verificationMethod"],
    )
    recipient.storage = None
    recipient.get_public_profile = KestrelAgent.get_public_profile.__get__(recipient)
    recipient.features = {}
    recipient._agent_name = "Live Name"
    recipient.resolve_effective_name = KestrelAgent.resolve_effective_name.__get__(
        recipient
    )
    hosted.manager.register_provider(
        "test",
        [AgentSkill(
            id="ask", name="Ask", description="Ask", tags=["chat"],
            input_modes=getattr(request, "param", ()),
        )],
        object(),
    )
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    native = await prepare_hosted_native_publication(
        app,
        hosted.host,
        "registered-agent",
        recipient,
        {
            "KESTREL_BASE_URL": "https://native.test",
            "KESTREL_A2A_DISCOVERY_AGENT": "registered-agent",
            "KESTREL_A2A_PUSH_ENABLED": "false",  # authority fixture has no resident runtime
        },
    )
    recipient._native_a2a_publication = native
    yield SimpleNamespace(**vars(hosted), app=app, publication=native)
    async with hosted.host.a2a_lifecycle_lease():
        native.withdraw()


async def test_manager_commits_native_routes_and_card_as_one_publication(publication):
    import httpx
    from kestrel_sdk.native_a2a.types import AgentCard
    from google.protobuf.json_format import ParseDict
    from starlette.exceptions import HTTPException

    from kestrel_sovereign.a2a.native_card import verify_native_agent_card
    from kestrel_sovereign.a2a.native_routes import native_card_path

    p = publication
    assert p.app.routes == []
    async with p.host.a2a_lifecycle_lease():
        p.host._register_agent("registered-agent", p.recipient)
    assert len(p.app.routes) == 3
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(p.app), base_url="https://native.test"
    ) as http:
        direct = await http.get(native_card_path("registered-agent"))
        root = await http.get("/.well-known/agent-card.json")
        assert direct.status_code == root.status_code == 200
        for response in (direct, root):
            assert set(response.headers["cache-control"].split(", ")) == {"no-cache", "max-age=0"}
        assert direct.json() == root.json()
        verify_native_agent_card(
            ParseDict(root.json(), AgentCard()),
            signing_did=p.recipient.identity.signing_did,
            trusted_document={
                "id": p.recipient.identity.signing_did,
                "verificationMethod": p.recipient.identity.new_verification_methods,
            },
        )
        etag = direct.headers["etag"]
        for path in (native_card_path("registered-agent"), "/.well-known/agent-card.json"):
            unchanged = await http.get(path, headers={"If-None-Match": etag})
            assert unchanged.status_code == 304
            assert unchanged.headers["etag"] == etag
            assert set(unchanged.headers["cache-control"].split(", ")) == {"no-cache", "max-age=0"}
        p.recipient._agent_name = "Session Rename"
        renamed = await http.get(
            native_card_path("registered-agent"), headers={"If-None-Match": etag}
        )
        assert renamed.status_code == 200 and renamed.json()["name"] == "Session Rename"
        assert renamed.headers["etag"] != etag
        assert (
            renamed.json()["supportedInterfaces"]
            == direct.json()["supportedInterfaces"]
        )
        async with p.host.a2a_lifecycle_lease():
            p.host._withdraw_initialized_agent("registered-agent", p.recipient)
        assert p.app.routes == []
        for path in (native_card_path("registered-agent"), "/.well-known/agent-card.json"):
            assert (await http.get(path, headers={"If-None-Match": etag})).status_code == 404
        with pytest.raises(HTTPException) as denied:
            await p.publication.get_card()
        assert denied.value.status_code == 404


@pytest.mark.parametrize("fault", ["policy", "identity", "registration"])
async def test_public_card_revalidates_the_exact_recipient_generation(
    publication, fault, monkeypatch
):
    import httpx
    from starlette.exceptions import HTTPException

    from kestrel_sovereign import server
    from kestrel_sovereign.a2a.native_routes import native_card_path
    from kestrel_sovereign.server import health_check, health_detailed

    # The public probe caches its card verdict (#4527); this test is about
    # the verdict, so read it on every request.
    monkeypatch.setattr(server, "_A2A_CARD_VERDICT_TTL_S", 0.0)
    p = publication
    p.app.state.agent_manager = p.host
    p.app.state.required_a2a_card_keys = frozenset({"registered-agent"})
    p.app.add_api_route("/health", health_check)
    p.app.add_api_route("/health/detailed", health_detailed)
    async with p.host.a2a_lifecycle_lease():
        p.host._register_agent("registered-agent", p.recipient)
    paths = (native_card_path("registered-agent"), "/.well-known/agent-card.json")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(p.app), base_url="https://native.test"
    ) as http:
        original = [await http.get(path) for path in paths]
        assert all(response.status_code == 200 for response in original)
        assert (await http.get("/health")).status_code == 200
        async with p.host.a2a_lifecycle_lease():
            if fault == "policy":
                p.host.install_a2a_hosted_policy(
                    p.recipient,
                    resolver=p.policy.resolver,
                    authorizer=p.policy.authorizer,
                    router=p.policy.router,
                    requester=p.policy.requester,
                )
            elif fault == "identity":
                p.recipient.identity = replace(
                    p.recipient.identity, new_verification_methods=[]
                )
            else:
                p.host._agents["registered-agent"] = SimpleNamespace(**vars(p.recipient))
        for path, response in zip(paths, original, strict=True):
            # The live recipient gate precedes conditional caching. Neither
            # the old validator nor a wildcard can revalidate withdrawn policy.
            for validator in (response.headers["etag"], "*"):
                denied = await http.get(path, headers={"If-None-Match": validator})
                assert denied.status_code == 403
        with pytest.raises(HTTPException) as denied:
            await p.publication.get_card()
        assert denied.value.status_code == 403
        assert (await http.get("/health")).status_code == 503
        detail = await http.get("/health/detailed")
        assert detail.status_code == 503
        assert detail.json()["missing_a2a_card_registrations"] == ["registered-agent"]
        if fault != "registration":
            assert "registered-agent" in detail.json()["agents"]


async def test_native_publication_failure_withdraws_manager_registration(publication):
    from starlette.responses import Response
    from starlette.routing import Route

    p = publication
    conflict = Route("/.well-known/agent-card.json", lambda request: Response())
    p.app.routes.append(conflict)
    async with p.host.a2a_lifecycle_lease():
        with pytest.raises(RuntimeError, match="already owned"):
            p.host._register_agent("registered-agent", p.recipient)
    assert p.host.get_agent("registered-agent") is None
    assert p.host.a2a_hosted_policy_for(p.recipient) is None
    assert p.app.routes == [conflict]


async def test_public_card_holds_generation_through_async_profile_read(publication):
    p = publication
    async with p.host.a2a_lifecycle_lease():
        p.host._register_agent("registered-agent", p.recipient)
    reading, resume, attempted, changed = (asyncio.Event() for _ in range(4))

    class Storage:
        async def get_node(self, agent_id):
            assert agent_id == p.recipient.agent_id
            reading.set()
            await resume.wait()
            # This read also uses the actual native SQLite/PostgreSQL connection.
            await p.backend.fetch_one("SELECT principal FROM native_test_principals")
            return SimpleNamespace(properties={"description": "Public description"})

    async def replace_policy():
        attempted.set()
        async with p.host.a2a_lifecycle_lease():
            changed.set()
            p.host.install_a2a_hosted_policy(
                p.recipient,
                resolver=p.policy.resolver,
                authorizer=p.policy.authorizer,
                router=p.policy.router,
                requester=p.policy.requester,
            )

    p.recipient.storage = Storage()
    card_read = asyncio.create_task(p.publication.get_card())
    writer = None
    try:
        await asyncio.wait_for(reading.wait(), timeout=2)
        writer = asyncio.create_task(replace_policy())
        await asyncio.wait_for(attempted.wait(), timeout=2)
        assert not changed.is_set(), (
            "Card profile I/O must retain its recipient generation"
        )
        resume.set()
        card = await asyncio.wait_for(card_read, timeout=2)
        assert card.description == "Public description"
        await asyncio.wait_for(writer, timeout=2)
    finally:
        resume.set()
        await asyncio.gather(
            card_read, *([writer] if writer is not None else []), return_exceptions=True
        )


async def test_private_native_preparation_refuses_bad_identity_before_routes(
    publication,
):
    from kestrel_sovereign.a2a.native_publication import (
        NativeA2APublication,
        NativeHostingConfiguration,
    )

    p = publication
    p.recipient.identity = None
    with pytest.raises(ValueError, match="hybrid recipient identity"):
        await NativeA2APublication.prepare(
            p.app.state.native_a2a_http,
            p.recipient,
            "registered-agent",
            NativeHostingConfiguration("https://native.test"),
            guard_factory=lambda: p.guard,
        )
    assert p.app.routes == []


async def test_native_preparation_refuses_registry_from_another_app(publication):
    from starlette.applications import Starlette

    from kestrel_sovereign.a2a.native_publication import (
        prepare_hosted_native_publication,
    )

    other_app = Starlette()
    other_app.state.native_a2a_http = publication.app.state.native_a2a_http
    with pytest.raises(ValueError, match="different application"):
        await prepare_hosted_native_publication(
            other_app,
            publication.host,
            "registered-agent",
            publication.recipient,
            {"KESTREL_BASE_URL": "https://native.test"},
        )
    assert other_app.routes == publication.app.routes == []


@pytest.mark.parametrize("changed", ["signing DID", "signing keys", "tenant", "database", None])
@pytest.mark.parametrize("native_a2a_backend_factory", ["sqlite"], indirect=True)
async def test_seeded_route_publishes_only_the_pinned_signer_and_boot_tenant(
    publication, tmp_path, changed, monkeypatch,
):
    import httpx
    import json
    import time
    from pathlib import Path
    from uuid import uuid4

    from google.protobuf.json_format import MessageToDict

    from kestrel_sovereign.a2a.native_card import REQUIRED_NATIVE_EXTENSIONS
    from kestrel_sovereign.a2a.native_publication import prepare_hosted_native_publication
    from kestrel_sovereign.a2a.native_sender import SENDER_PROOF_HEADER, sign_native_request
    from kestrel_sovereign import server
    from kestrel_sovereign.identity.demo_seed import DEMO_SEED_STATE_TABLE, demo_signing_key_fingerprint
    from kestrel_sovereign.server import health_check

    # The public probe caches its card verdict (#4527); this test is about
    # the verdict, so read it on every request.
    monkeypatch.setattr(server, "_A2A_CARD_VERDICT_TTL_S", 0.0)
    p = publication
    did = p.recipient.identity.signing_did
    tenant = p.recipient.task_manager.task_store.scope.tenant
    configured_tenant = "stale-tenant" if changed == "tenant" else tenant.rsplit("-", 1)[0]
    database_status = Path(p.backend.db_path).stat()
    manifest = tmp_path / "demo.seeds.toml"
    pinned_did = "did:web:public.test:other" if changed == "signing DID" else did
    fingerprint = demo_signing_key_fingerprint(p.recipient.identity)
    manifest.write_text(
        f'[registered-agent]\ndid = "{pinned_did}"\nsigning_key_fingerprint = "{fingerprint}"\n'
    )
    if changed != "database":
        await p.backend.execute(
            f"CREATE TABLE {DEMO_SEED_STATE_TABLE} (tenant TEXT, signing_keys TEXT)"
        )
        await p.backend.execute(
            f"INSERT INTO {DEMO_SEED_STATE_TABLE} VALUES (?, ?)",
            (configured_tenant, "different-keys" if changed == "signing keys" else fingerprint),
        )
    environment = {
        "KESTREL_BASE_URL": "https://native.test",
        "KESTREL_A2A_DISCOVERY_AGENT": "registered-agent",
        "KESTREL_A2A_PUSH_ENABLED": "false",
        "KESTREL_A2A_EPHEMERAL_TENANT": configured_tenant,
        "KESTREL_DEMO_SEED_MANIFEST": str(manifest),
        "KESTREL_DEMO_DATABASE_IDENTITIES": json.dumps({
            "registered-agent": [database_status.st_dev, database_status.st_ino],
        }),
    }
    preparation = prepare_hosted_native_publication(
        p.app, p.host, "registered-agent", p.recipient, environment,
    )
    if changed is not None:
        with pytest.raises(ValueError, match=changed):
            await preparation
        assert p.app.routes == []
        return
    native = await preparation
    p.recipient._native_a2a_publication = native
    try:
        async with p.host.a2a_lifecycle_lease():
            p.host._register_agent("registered-agent", p.recipient)
        card = await native.get_card()
        assert {interface.tenant for interface in card.supported_interfaces} == {tenant}
        p.app.state.agent_manager = p.host
        p.app.add_api_route("/health", health_check)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(p.app), base_url="https://native.test",
        ) as http:
            p.app.state.required_a2a_card_keys = frozenset({"registered-agent", "missing-peer"})
            assert (await http.get("/health")).status_code == 503
            p.app.state.required_a2a_card_keys = frozenset({"registered-agent"})
            assert (await http.get("/health")).status_code == 200
            await p.backend.execute(f"DELETE FROM {DEMO_SEED_STATE_TABLE}")
            assert (await http.get("/.well-known/agent-card.json")).status_code == 503
            assert (await http.get("/health")).status_code == 503
            send_request = SendMessageRequest(
                tenant=tenant, message=new_text_message("Seed marker was withdrawn", role=Role.ROLE_USER),
            )
            rpc = next(
                interface.url for interface in card.supported_interfaces
                if interface.protocol_binding == "JSONRPC"
            )
            for operation in ("SendMessage", "SendStreamingMessage"):
                nonce, timestamp = uuid4().hex, int(time.time())
                proof = sign_native_request(
                    p.signing[0], send_request, sender=SENDER, recipient=p.scope.recipient_id,
                    operation=operation, timestamp=timestamp, nonce=nonce,
                    extensions=REQUIRED_NATIVE_EXTENSIONS, classical_kid="key-1", pq_kid="key-2",
                    policy=p.guard.proof_policy,
                )
                headers = {
                    "Accept": "application/json, text/event-stream",
                    "A2A-Version": "1.0",
                    "A2A-Extensions": ",".join(sorted(REQUIRED_NATIVE_EXTENSIONS)),
                }
                body = {
                    "jsonrpc": "2.0", "id": 1, "method": operation,
                    "params": MessageToDict(send_request),
                }
                malformed = await http.post(
                    rpc, headers={**headers, SENDER_PROOF_HEADER: "malformed"}, json=body,
                )
                assert "A2A sender proof was not accepted" in malformed.text
                response = await http.post(
                    rpc, headers={**headers, SENDER_PROOF_HEADER: proof}, json=body,
                )
                assert "Seeded demo database unavailable" in response.text
                assert await p.guard.replay_store.reserve(SENDER, nonce, now_ts=timestamp, ttl_seconds=300)
            assert await p.recipient.task_manager.list_tasks(recipient_agent_id=p.scope.recipient_id) == []
    finally:
        async with p.host.a2a_lifecycle_lease():
            native.withdraw()


async def test_policy_revocation_precedes_route_cleanup_failure(publication):
    from starlette.exceptions import HTTPException

    p = publication
    async with p.host.a2a_lifecycle_lease():
        p.host._register_agent("registered-agent", p.recipient)
    binding = p.publication._binding
    missing_route = binding.card_routes[0]
    p.app.routes.remove(missing_route)
    try:
        async with p.host.a2a_lifecycle_lease():
            with pytest.raises(RuntimeError, match="lost its published route"):
                p.host._revoke_a2a_hosted_policy(p.recipient)
        assert p.host.a2a_hosted_policy_for(p.recipient) is None
        # Even a retained SDK handler must fail its original policy guard.
        async with p.host.a2a_execution_lease():
            with pytest.raises(HTTPException) as denied:
                p.publication._guard.authority_factory().require_current(None)
        assert denied.value.status_code == 403
    finally:
        p.app.routes.append(missing_route)


@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
async def test_actual_host_onboarding_publication_discovery_and_sdk_request(
    publication, monkeypatch, protocol
):
    import time
    from uuid import uuid4

    import httpx
    from kestrel_sdk.native_a2a.client import ClientConfig, ClientFactory
    from kestrel_sdk.native_a2a.client.card_resolver import A2ACardResolver
    from kestrel_sdk.native_a2a.types import GetTaskRequest
    from kestrel_sdk.native_a2a.utils.errors import TaskNotFoundError
    from fastapi import FastAPI
    from starlette.middleware.sessions import SessionMiddleware

    from kestrel_sovereign import server
    from kestrel_sovereign.a2a.native_card import (
        REQUIRED_NATIVE_EXTENSIONS,
        verify_native_agent_card,
    )
    from kestrel_sovereign.a2a.native_client import NativeSenderInterceptor
    from kestrel_sovereign.a2a.native_routes import native_card_path

    p = publication
    monkeypatch.setenv("KESTREL_BASE_URL", "https://native.test")
    monkeypatch.setenv("KESTREL_A2A_DISCOVERY_AGENT", "registered-agent")
    monkeypatch.setenv("KESTREL_A2A_PUSH_ENABLED", "false")  # policy fixture has no resident runtime
    operator_checks = []

    def operator_key():
        operator_checks.append(True)
        return "operator-key"

    monkeypatch.setattr(server, "get_api_key", operator_key)
    app = FastAPI()
    app.state.agent_manager = p.host
    app.middleware("http")(server.auth_middleware)
    app.add_middleware(SessionMiddleware, secret_key="native-publication-test")
    async with p.host.a2a_lifecycle_lease():
        p.host._agents.pop("registered-agent")
        p.host._agent_names.pop(p.recipient.agent_id)
        p.host._onboarding_agents["registered-agent"] = p.recipient
        rollback = await server._onboard_host_registered_agent(
            app, p.host, "registered-agent", p.recipient
        )
        native = p.recipient._native_a2a_publication
        assert not app.state.native_a2a_http._registrations
        assert p.host.get_agent("registered-agent") is None
        p.host._register_agent("registered-agent", p.recipient)
        p.host._onboarding_agents.pop("registered-agent")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app),
        base_url="https://native.test",
        headers={"A2A-Version": "1.0"},
    ) as http:

        def verifier(card):
            verify_native_agent_card(
                card,
                signing_did=p.recipient.identity.signing_did,
                trusted_document={
                    "id": p.recipient.identity.signing_did,
                    "verificationMethod": p.recipient.identity.new_verification_methods,
                },
            )

        card = await A2ACardResolver(http, "https://native.test").get_agent_card(
            signature_verifier=verifier
        )
        assert await native.get_card() == card
        interceptor = NativeSenderInterceptor(
            keypair=p.signing[0],
            sender=SENDER,
            recipient=p.scope,
            extensions=REQUIRED_NATIVE_EXTENSIONS,
            policy=p.guard.proof_policy,
            classical_kid="key-1",
            pq_kid="key-2",
            clock=time.time,
            nonce=lambda: uuid4().hex,
        )
        sdk = ClientFactory(
            ClientConfig(
                httpx_client=http,
                streaming=False,
                supported_protocol_bindings=[protocol],
            )
        ).create(card, interceptors=[interceptor])
        with pytest.raises(TaskNotFoundError):
            await sdk.get_task(GetTaskRequest(id="missing", tenant=p.scope.tenant))
        assert not operator_checks, (
            "Published discovery and SDK routes must not enter operator auth"
        )
        # Only the installed card route's actual read methods are public.
        assert (
            await http.post(native_card_path("registered-agent"))
        ).status_code == 401
        assert operator_checks
        async with p.host.a2a_lifecycle_lease():
            p.host._withdraw_initialized_agent("registered-agent", p.recipient)
            await rollback()
        assert not app.state.native_a2a_http._registrations


@pytest.fixture(scope="module")
def hosted_recipient_signing():
    return signing_identity("did:web:recipient.test:agent")


@pytest_asyncio.fixture
async def hosted(native_request_admission, hosted_recipient_signing, tmp_path):
    from kestrel_sovereign.features.peers.directory import PeerRequester
    from kestrel_sovereign.multi_agent.agent_manager import AgentManager

    admission = native_request_admission
    host = AgentManager(
        base_data_dir=tmp_path, startup_runtime_env={}, startup_roster_enabled=False
    )

    def agent(did, document):
        return SimpleNamespace(
            did=did,
            agent_id=did,
            identity=SimpleNamespace(
                is_hybrid=True,
                signing_did=document["id"],
                new_verification_methods=document["verificationMethod"],
            ),
        )

    recipient = agent(admission.scope.recipient_id, hosted_recipient_signing[1])
    recipient.task_manager = admission.manager
    sender = agent(PRINCIPAL, admission.signing[1])
    host._agents.update({"registered-agent": recipient, "sender": sender})
    host._agent_names.update({recipient.did: "registered-agent", sender.did: "sender"})
    requester = PeerRequester(recipient.did, object())

    class DirectoryPolicy:
        async def authorize_inbound_sender(self, selected_requester, sender_id):
            assert host.a2a_lifecycle_lease().locked()
            assert selected_requester is requester
            row = await admission.backend.fetch_one(
                "SELECT principal FROM native_test_principals WHERE principal = ?",
                (sender_id,),
            )
            return row is not None

    router = DirectoryPolicy()
    recipient.peer_directory_router = router
    recipient.peer_requester = requester
    resolver = HostA2ADidResolver(host, recipient=recipient)
    authorizer = RecipientA2ASenderAuthorizer(host, recipient=recipient)
    async with host.a2a_lifecycle_lease():
        policy = host.install_a2a_hosted_policy(
            recipient,
            resolver=resolver.resolve,
            authorizer=authorizer,
            router=router,
            requester=requester,
        )
        guard = create_hosted_native_guard(
            host,
            routing_key="registered-agent",
            recipient=recipient,
            required_extensions=EXTENSIONS,
            proof_policy=admission.guard.proof_policy,
            clock=lambda: NOW,
        )
    yield SimpleNamespace(
        **(
            vars(admission)
            | {
                "host": host,
                "recipient": recipient,
                "sender": sender,
                "guard": guard,
                "policy": policy,
                "actor": agent,
            }
        )
    )


@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
async def test_hosted_native_guard_uses_actual_directory_and_stable_principal(
    hosted, protocol
):
    params = send(hosted)
    async with hosted.guard.admit(
        params, "SendMessage", signed_context(hosted, params, protocol=protocol)
    ) as admitted:
        assert admitted.principal_id == PRINCIPAL
        task = await hosted.manager.create_task(
            admitted.request, creator_agent_id=admitted.principal_id
        )
    snapshot = await hosted.manager.get_task_snapshot(
        task.id, recipient_agent_id=hosted.scope.recipient_id
    )
    assert snapshot.ownership.creator_agent_id == PRINCIPAL
    assert snapshot.ownership.tenant == hosted.scope.tenant


@pytest.mark.parametrize(
    "fault, seeded",
    [("policy", False), ("recipient", False), ("recipient-identity", False),
     ("task-manager", False), ("task-store", False), ("task-manager", True)],
)
async def test_retired_host_generation_never_admits_or_revalidates_a_request(
    hosted, fault, seeded,
):
    from starlette.exceptions import HTTPException

    params = send(hosted)
    guard = hosted.guard
    if seeded:
        async def check_recipient_custody():
            await hosted.recipient.task_manager.task_store.backend.fetch_one("SELECT 1")

        guard = replace(guard, check_recipient_custody=check_recipient_custody)
    async with guard.admit(
        params, "SendMessage", signed_context(hosted, params)
    ) as admitted:
        pass
    async with hosted.host.a2a_lifecycle_lease():
        if fault == "policy":
            hosted.host.install_a2a_hosted_policy(
                hosted.recipient,
                resolver=hosted.policy.resolver,
                authorizer=hosted.policy.authorizer,
                router=hosted.policy.router,
                requester=hosted.policy.requester,
            )
        elif fault == "recipient":
            hosted.host._agents["registered-agent"] = SimpleNamespace(
                **vars(hosted.recipient)
            )
        elif fault == "recipient-identity":
            hosted.recipient.identity = SimpleNamespace(
                **vars(hosted.recipient.identity)
            )
        elif fault == "task-manager":
            hosted.recipient.task_manager = None
        else:
            from kestrel_sovereign.a2a.stores.unified.task_store import TaskStore

            hosted.manager.task_store = TaskStore(
                hosted.backend, scope=hosted.scope, owns_backend=False
            )
    with pytest.raises(HTTPException) as denied:
        async with guard.hold_authority(admitted):
            pytest.fail("An old request retained a retired host generation")
    assert denied.value.status_code == 403
    with pytest.raises(HTTPException) as denied:
        async with guard.admit(
            params, "SendMessage", signed_context(hosted, params)
        ):
            pytest.fail("A retired host generation admitted a new request")
    assert denied.value.status_code == 403
    assert await hosted.backend.fetch_all("SELECT id FROM a2a_tasks") == []


@pytest.mark.parametrize("phase", ["resolve", "authorize", "wait"])
async def test_replacing_sender_with_same_keys_does_not_retain_authority(hosted, phase):
    from starlette.exceptions import HTTPException

    def replace_sender():
        hosted.host._agents["sender"] = SimpleNamespace(**vars(hosted.sender))

    async def authorize(did):
        principal = await hosted.policy.authorizer.authorize_principal_with_policy(
            did, router=hosted.policy.router, requester=hosted.policy.requester
        )
        replace_sender()
        return principal

    if phase != "wait":
        factory = hosted.guard.authority_factory

        def authority():
            original = factory()
            if phase == "resolve":

                async def witnessed_resolve(did):
                    document = await original.resolver(did)
                    replace_sender()
                    return document

                return replace(original, resolver=witnessed_resolve)
            return replace(original, authorize_sender=authorize)

        guard = replace(hosted.guard, authority_factory=authority)
    else:
        guard = hosted.guard
    params = send(hosted)
    if phase == "wait":
        async with guard.admit(
            params, "SendMessage", signed_context(hosted, params)
        ) as admitted:
            pass
        replace_sender()
        operation = guard.hold_authority(admitted)
    else:
        operation = guard.admit(params, "SendMessage", signed_context(hosted, params))
    with pytest.raises(HTTPException) as denied:
        async with operation:
            pytest.fail("A replacement sender inherited an older request's authority")
    assert denied.value.status_code == 403


async def test_local_sender_requires_the_hosts_exact_verification_document(hosted):
    from starlette.exceptions import HTTPException

    substituted = signing_identity(SENDER)
    factory = hosted.guard.authority_factory

    def authority():
        original = factory()

        async def resolve(did):
            await original.resolver(did)
            return substituted[1]

        return replace(original, resolver=resolve)

    guard = replace(hosted.guard, authority_factory=authority)
    adversarial = SimpleNamespace(
        **(vars(hosted) | {"guard": guard, "signing": substituted})
    )
    params = send(adversarial)
    with pytest.raises(HTTPException) as denied:
        async with guard.admit(
            params, "SendMessage", signed_context(adversarial, params)
        ):
            pytest.fail(
                "A substituted DID document replaced the host's sender identity"
            )
    assert denied.value.status_code == 403
    assert await hosted.backend.fetch_all("SELECT id FROM a2a_tasks") == []


async def test_host_directory_storage_failure_is_not_a_policy_denial(hosted):
    await hosted.backend.execute("DROP TABLE native_test_principals")
    params = send(hosted)
    with pytest.raises(ExecutionAuthorityError, match="authentication I/O failed") as failed:
        async with hosted.guard.admit(
            params, "SendMessage", signed_context(hosted, params)
        ):
            pytest.fail("A broken directory admitted a request")
    assert isinstance(failed.value.__cause__, QueryError)
    assert is_execution_control_error(failed.value)
    assert await hosted.backend.fetch_all("SELECT id FROM a2a_tasks") == []


@pytest.mark.parametrize(
    "fault,error",
    [
        ("routing-key", ValueError),
        ("policy", ValueError),
        ("hybrid", ValueError),
        ("ambiguous", ValueError),
        ("task-manager", TypeError),
    ],
)
async def test_host_guard_cannot_publish_without_concrete_identity_and_policy(
    hosted, fault, error
):
    routing_key = "registered-agent"
    async with hosted.host.a2a_lifecycle_lease():
        if fault == "routing-key":
            routing_key = "REGISTERED-AGENT"
        elif fault == "policy":
            hosted.host._a2a_hosted_policies.clear()
        elif fault == "hybrid":
            hosted.recipient.identity.is_hybrid = False
        elif fault == "ambiguous":
            hosted.host._agents["duplicate"] = hosted.actor(
                "did:kestrel:duplicate",
                {
                    "id": hosted.recipient.identity.signing_did,
                    "verificationMethod": hosted.recipient.identity.new_verification_methods,
                },
            )
        else:
            hosted.recipient.task_manager = None
        with pytest.raises(error, match="Native hosting requires"):
            create_hosted_native_guard(
                hosted.host,
                routing_key=routing_key,
                recipient=hosted.recipient,
                required_extensions=EXTENSIONS,
                proof_policy=hosted.guard.proof_policy,
                clock=lambda: NOW,
            )


async def test_overlapping_sender_verifications_keep_separate_identity_witnesses(
    hosted,
):
    second_did = "did:web:second.test:agent"
    second_principal = "did:kestrel:second-sender"
    signing = signing_identity(second_did)
    entered = asyncio.Event()
    release = asyncio.Event()

    class CoordinatedResolver:
        async def resolve(self, did):
            document = hosted.policy.resolver(did)
            if did == SENDER:
                entered.set()
                await release.wait()
            return document

    await hosted.backend.execute(
        "INSERT INTO native_test_principals VALUES (?, ?)",
        (second_did, second_principal),
    )
    async with hosted.host.a2a_lifecycle_lease():
        hosted.host._agents["second"] = hosted.actor(second_principal, signing[1])
        hosted.host._agent_names[second_principal] = "second"
        hosted.host.install_a2a_hosted_policy(
            hosted.recipient,
            resolver=CoordinatedResolver().resolve,
            authorizer=hosted.policy.authorizer,
            router=hosted.policy.router,
            requester=hosted.policy.requester,
        )
        guard = create_hosted_native_guard(
            hosted.host,
            routing_key="registered-agent",
            recipient=hosted.recipient,
            required_extensions=EXTENSIONS,
            proof_policy=hosted.guard.proof_policy,
            clock=lambda: NOW,
        )
    first = SimpleNamespace(**(vars(hosted) | {"guard": guard}))
    second = SimpleNamespace(**(vars(first) | {"signing": signing}))

    async def admit(admission, sender):
        params = send(admission)
        context = signed_context(admission, params, proof_changes={"sender": sender})
        async with guard.admit(params, "SendMessage", context) as granted:
            return granted

    pending = asyncio.create_task(admit(first, SENDER))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        other = await asyncio.wait_for(admit(second, second_did), 5)
        release.set()
        original = await asyncio.wait_for(pending, 5)
        assert original.principal_id == PRINCIPAL
        assert other.principal_id == second_principal
        assert original.authority is not other.authority
        async with guard.hold_authority(original):
            pass
        async with guard.hold_authority(other):
            pass
    finally:
        release.set()
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.parametrize("owns_backend", [False, True])
async def test_native_factory_initializes_one_backend_and_honors_its_owner(
    native_a2a_backend_factory,
    owns_backend,
):
    backend = native_a2a_backend_factory()
    await backend.connect()
    submitted = []
    scope = NativeRecipientScope("did:kestrel:recipient", "tenant")
    manager = TaskManager.from_backend(
        backend,
        scope=scope,
        owns_backend=owns_backend,
        on_task_submitted=submitted.append,
    )
    try:
        stores = [
            manager.task_store,
            manager.context_store,
            manager.session_service,
            manager.observability_store,
            manager.memory_service,
            manager.feedback_store,
        ]
        assert all(store.backend is backend for store in stores)
        await manager.initialize()
        task = await manager.create_task(
            SendMessageRequest(
                tenant="tenant",
                message=new_text_message("native request", role=Role.ROLE_USER),
            ),
            creator_agent_id="did:kestrel:sender",
        )
        assert submitted[0].task == task
        assert submitted[0].ownership.recipient_agent_id == scope.recipient_id
        assert submitted[0].ownership.tenant == scope.tenant
        await manager.close()
        assert backend.is_connected is (not owns_backend)
        if not owns_backend:
            assert await backend.fetch_one("SELECT 1") == (1,)
    finally:
        await manager.close()
        await backend.close()


async def test_owned_sqlite_factory_uses_the_same_native_admission_contract(tmp_path):
    scope = NativeRecipientScope("did:kestrel:standalone")
    manager = await create_task_manager(str(tmp_path / "standalone.db"), scope=scope)
    backend = manager.task_store.backend
    try:
        task = await manager.create_task(
            SendMessageRequest(
                message=new_text_message("native request", role=Role.ROLE_USER)
            ),
            creator_agent_id="did:kestrel:sender",
        )
        view = await manager.get_task_snapshot(
            task.id, recipient_agent_id=scope.recipient_id
        )
        assert view.ownership.creator_agent_id == "did:kestrel:sender"
    finally:
        await manager.close()
    assert not backend.is_connected


@asynccontextmanager
async def _host_primary_services(backend, root):
    """Own the actual host storage and LLM services through construction."""
    from kestrel_sovereign.llm.service import LLMService
    from kestrel_sovereign.storage import AsyncStorage

    storage = AsyncStorage(backend=backend, agent_id="did:kestrel:host")
    async with AsyncExitStack() as resources:
        resources.push_async_callback(storage.close)
        await storage.initialize()
        llm = LLMService(usage_db=storage.db, agent_data_dir=root)
        resources.push_async_callback(llm.close)
        yield storage, llm


async def test_host_primary_service_constructor_refusal_retires_actual_storage(
    native_a2a_backend_factory, tmp_path,
):
    from kestrel_sovereign.llm.provider_policy import ProviderPolicyConfigError
    from kestrel_sovereign.paths import project_dir

    config = project_dir() / "kestrel.toml"
    config.write_text('[llm]\ndenied_providers = 42\n', encoding="utf-8")
    backend = native_a2a_backend_factory()
    try:
        with pytest.raises(ProviderPolicyConfigError, match="must be a list"):
            async with _host_primary_services(backend, tmp_path):
                raise AssertionError("The real malformed LLM config was accepted")
        assert not backend.is_connected, "Failed service construction leaked actual storage"
    finally:
        # Negative-test cleanup, not a product or fixture retirement receipt.
        await backend.close()


@pytest.mark.parametrize("broken_session_schema, ephemeral", [(True, False), (False, False), (False, True)])
async def test_actual_host_signal_boot_borrows_native_storage_and_rolls_back(
    native_a2a_backend_factory,
    tmp_path,
    broken_session_schema,
    ephemeral,
    monkeypatch,
):
    # Imports happen after the suite has isolated every runtime/config path.
    from kestrel_sovereign.agent.boot import BootContext
    from kestrel_sovereign.features.base import Feature, tool
    from kestrel_sovereign.features.privacy import PrivacyAgent
    from kestrel_sovereign.kestrel_agent import KestrelAgent
    from kestrel_sovereign.privacy import PrivacyMode
    from kestrel_sovereign.storage import PrivacyEnforcingStorage

    backend = native_a2a_backend_factory()
    # Real service construction must not discover cloud instance credentials
    # during this offline native storage/signal test.
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    if ephemeral:
        monkeypatch.setenv("KESTREL_A2A_EPHEMERAL_TENANT", "demo-boot")
        monkeypatch.setenv("KESTREL_DEPLOYMENT_PERSISTENCE", "ephemeral_demo")
    services = AsyncExitStack()
    ctx = None
    try:
        storage, llm = await services.enter_async_context(_host_primary_services(backend, tmp_path))
        agent = KestrelAgent(
            "did:kestrel:host",
            storage_path=str(tmp_path / "host.db"),
            llm_service=llm,
            db_backend=backend.backend_type,
            sync_enabled=False,
            allowed_features=set(),
        )
        agent._raw_storage = storage
        agent.storage = PrivacyEnforcingStorage(storage, PrivacyMode.NORMAL)
        agent.privacy_agent = PrivacyAgent(storage, PrivacyMode.NORMAL)
        ctx = BootContext(custody=agent._custody)
        if broken_session_schema:
            # A real SQL failure after task/context initialization proves the
            # rollback owner was registered before initialize's first await.
            await backend.execute_script(
                "CREATE TABLE a2a_sessions (id TEXT PRIMARY KEY)"
            )
            with pytest.raises(TransactionError, match="agent_name"):
                await agent._boot_phase_a2a_observability_signals(ctx)
            for table in ("a2a_tasks", "a2a_contexts", "a2a_protocol_schema"):
                assert not await backend.table_exists(table)
            assert "task_manager" in ctx.rollback_labels
            assert agent.task_manager is not None
        else:
            await agent._boot_phase_a2a_observability_signals(ctx)
            manager = agent.task_manager
            if ephemeral:
                scope = manager.task_store.scope
                assert scope.recipient_id == agent.did and scope.tenant.startswith("demo-boot-")
                assert scope != NativeRecipientScope.for_ephemeral_activation(agent.did, "demo-boot")
            else:
                assert manager.task_store.scope == NativeRecipientScope(agent.did)
            assert (
                manager.context_store.backend is manager.task_store.backend is backend
            )
            assert manager.session_service.backend is backend
            assert manager.feedback_store is agent.feedback_store
            assert manager.observability_store is agent.observability_store
            assert agent.dispatcher is not None
            assert agent.signal_registry.get("a2a.task_submitted") is not None
            assert agent.signal_registry.get("a2a.task_complete") is not None

            class NativeHostFeature(Feature):
                @property
                def tool_description(self):
                    return "Native host skill contribution"

                async def initialize(self):
                    pass

                @tool(
                    name="native_host_echo",
                    description="Echo JSON unchanged",
                    command_prefix="!native_host_echo",
                )
                async def echo(self, value: dict) -> dict:
                    return value

            feature = NativeHostFeature(agent)
            await agent._register_feature(feature)
            assert [skill.id for skill in manager.get_agent_skills()] == [
                "native_host_echo"
            ]
            assert manager.get_agent_for_skill("native_host_echo") == feature.name
            assert manager.get_agent_for_command("!native_host_echo") == (
                feature.name,
                "native_host_echo",
            )
            await agent._unregister_feature_runtime(feature)
            assert manager.get_agent_skills() == []
            assert manager.get_agent_for_command("!native_host_echo") is None
        await ctx.run_rollback()
        assert not ctx.rollback_errors
        assert agent.task_manager is None
        assert backend.is_connected
        assert await backend.fetch_one("SELECT 1") == (1,)
        if ephemeral:
            ctx = BootContext(custody=agent._custody)
            await agent._boot_phase_a2a_observability_signals(ctx)
            assert agent.task_manager.task_store.scope.tenant.startswith("demo-boot-")
            assert agent.task_manager.task_store.scope != scope
            await ctx.run_rollback()
            assert not ctx.rollback_errors
    finally:
        try:
            if ctx is not None:
                await ctx.run_rollback()
        finally:
            await services.aclose()


@asynccontextmanager
async def _cohosted_sender(p, register_recipient):
    """Install a co-hosted sender whose directory opens the real host session.

    ``register_recipient`` runs inside the same lifecycle lease that installs
    the sender's hosted policy.
    """
    from kestrel_sovereign.features.peers.directory import PeerIdentity, PeerRequester
    from kestrel_sovereign.identity.runtime_identity import AgentIdentity
    from tests.utils.native_a2a import manager_for

    p.app.state.agent_manager = p.host
    p.sender.identity = AgentIdentity(
        hybrid_keypair=p.signing[0],
        new_did=SENDER,
        new_verification_methods=p.signing[1]["verificationMethod"],
    )
    sender_manager = manager_for(
        p.backend,
        NativeRecipientScope(PRINCIPAL, "sender-tenant"),
        owns_backend=False,
    )
    await sender_manager.initialize()
    try:
        p.sender.task_manager = sender_manager
        requester = PeerRequester(PRINCIPAL, object())
        peer = PeerIdentity(p.recipient.did, "peer", "registered-agent", name="Peer")
        state = SimpleNamespace(allowed=True)

        class SenderDirectory:
            async def resolve_peer_by_agent_id(self, selected, agent_id):
                assert selected is requester
                return peer if state.allowed and agent_id == peer.agent_id else None

            async def resolve_peer(self, selected, name):
                assert selected is requester
                return peer if state.allowed and name == "Peer" else None

            async def authorize_inbound_sender(self, selected, sender_id):
                return selected is requester and state.allowed

            def open_a2a_session(self, selected, selected_peer):
                import httpx

                from kestrel_sovereign.a2a.native_publication import (
                    open_hosted_native_peer_session,
                )

                return open_hosted_native_peer_session(
                    p.app,
                    p.host,
                    sender=p.sender,
                    requester=selected,
                    peer=selected_peer,
                    timeout=httpx.Timeout(10),
                )

        directory = SenderDirectory()
        p.sender.peer_directory_router = directory
        p.sender.peer_requester = requester
        resolver = HostA2ADidResolver(p.host, recipient=p.sender)
        authorizer = RecipientA2ASenderAuthorizer(p.host, recipient=p.sender)
        async with p.host.a2a_lifecycle_lease():
            p.host.install_a2a_hosted_policy(
                p.sender,
                resolver=resolver.resolve,
                authorizer=authorizer,
                router=directory,
                requester=requester,
            )
            await register_recipient()
        yield SimpleNamespace(
            **vars(p),
            sender_manager=sender_manager,
            requester=requester,
            peer=peer,
            directory=directory,
            route_state=state,
        )
    finally:
        await sender_manager.close()


@pytest_asyncio.fixture(params=["", "/proxy"])
async def local_native_peer(publication, request):
    from kestrel_sovereign.a2a.native_publication import NativeHostingConfiguration
    from tests.utils.native_a2a import serve_native_app

    p = publication
    async with serve_native_app(p.app, root_path=request.param) as public_base:
        p.publication.configuration = NativeHostingConfiguration(public_base)

        async def register_recipient():
            p.host._register_agent("registered-agent", p.recipient)

        async with _cohosted_sender(p, register_recipient) as peer:
            yield peer


@pytest_asyncio.fixture(params=["loopback-base-url", "no-base-url"])
async def env_onboarded_peer(publication, monkeypatch, request):
    """Onboard the recipient through the real host hook from the environment (#3872)."""
    from urllib.parse import urlsplit

    from kestrel_sovereign import server
    from tests.utils.native_a2a import serve_native_app

    p = publication
    # A freshly onboarded agent has no publication; the fixture's was prepared
    # for another URL and is never published.
    vars(p.recipient).pop("_native_a2a_publication")
    async with serve_native_app(p.app) as public_base:
        assert public_base.startswith("http://127.0.0.1:")
        assert urlsplit(public_base).path == ""
        if request.param == "loopback-base-url":
            monkeypatch.setenv("KESTREL_BASE_URL", public_base)
        else:
            monkeypatch.delenv("KESTREL_BASE_URL", raising=False)
        monkeypatch.setenv("KESTREL_A2A_PUSH_ENABLED", "false")
        monkeypatch.delenv("KESTREL_A2A_DISCOVERY_AGENT", raising=False)
        rollback = None

        async def onboard_recipient():
            nonlocal rollback
            p.host._agents.pop("registered-agent")
            p.host._agent_names.pop(p.recipient.agent_id)
            p.host._onboarding_agents["registered-agent"] = p.recipient
            rollback = await server._onboard_host_registered_agent(
                p.app, p.host, "registered-agent", p.recipient
            )
            p.host._register_agent("registered-agent", p.recipient)
            p.host._onboarding_agents.pop("registered-agent")

        async with _cohosted_sender(p, onboard_recipient) as peer:
            try:
                yield SimpleNamespace(**vars(peer), base_url_set=request.param)
            finally:
                async with p.host.a2a_lifecycle_lease():
                    p.host._withdraw_initialized_agent("registered-agent", p.recipient)
                    await rollback()


async def test_same_host_session_uses_real_sdk_binding_and_creator_ledger(
    local_native_peer,
):
    from kestrel_sdk.native_a2a.types import Message, Part, Role, SendMessageRequest

    p = local_native_peer
    async with p.directory.open_a2a_session(p.requester, p.peer) as session:
        request = SendMessageRequest(
            tenant=session.recipient_scope.tenant,
            message=Message(
                message_id="hosted-native-message",
                role=Role.ROLE_USER,
                parts=[Part(text="Native same-host delivery")],
            ),
            configuration={"return_immediately": True},
        )
        dispatch, wire = await session.reserve(
            request, dispatch_tool="send_a2a_message", verb="message"
        )
        receipt = await session.send(dispatch, wire)
        assert receipt.dispatch.remote_task_id == receipt.response.id
        assert dispatch.dispatch_id != receipt.response.id
        snapshot = await p.manager.get_task_snapshot(
            receipt.response.id, recipient_agent_id=p.recipient.did
        )
        assert snapshot.ownership.creator_agent_id == PRINCIPAL
        assert snapshot.ownership.tenant == p.scope.tenant
        assert (
            await p.sender_manager.outbound_store.get(dispatch.dispatch_id)
        ) == receipt.dispatch
        observed = await session.get_task(receipt.dispatch)
        assert observed.response == receipt.response
        assert observed.dispatch.revision > receipt.dispatch.revision


async def test_hosted_peer_uses_configured_reconciliation_bounds_before_receipt_admission(
    local_native_peer, monkeypatch
):
    import httpx
    from kestrel_sdk.native_a2a.client.errors import A2AClientError

    from kestrel_sovereign.a2a.native_client import NativePeerProtocolError
    from kestrel_sovereign.a2a.stores.unified.outbound_store import DispatchState

    p = local_native_peer
    monkeypatch.setenv("KESTREL_A2A_RECONCILIATION_PAGE_SIZE", "1")
    monkeypatch.setenv("KESTREL_A2A_RECONCILIATION_MAX_PAGES", "1")
    async with p.directory.open_a2a_session(p.requester, p.peer) as session:
        async def reserve_task():
            return await session.reserve(
                SendMessageRequest(
                    tenant=session.recipient_scope.tenant,
                    message=new_text_message("Native bounded history", role=Role.ROLE_USER),
                    configuration={"return_immediately": True},
                ),
                dispatch_tool="send_a2a_task", verb="task",
            )

        first, first_wire = await reserve_task()
        await session.send(first, first_wire)
        lose_reply = True

        async def lose_original_reply(response):
            nonlocal lose_reply
            if lose_reply:
                lose_reply = False
                await response.aclose()
                raise httpx.ReadError("Lost the committed receipt", request=response.request)

        session._http.event_hooks["response"].append(lose_original_reply)
        dispatch, wire = await reserve_task()
        with pytest.raises(A2AClientError, match="Lost the committed receipt"):
            await session.send(dispatch, wire)
        unknown = await p.sender_manager.outbound_store.get(dispatch.dispatch_id)
        assert unknown.state is DispatchState.UNKNOWN
        with pytest.raises(NativePeerProtocolError, match="page budget"):
            await session.reconcile(unknown)
        assert await p.sender_manager.outbound_store.get(dispatch.dispatch_id) == unknown
        assert len(await p.manager.list_tasks(recipient_agent_id=p.recipient.did)) == 2


async def test_native_peer_message_tool_reaches_official_host_binding(
    local_native_peer,
):
    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    result = await feature.send_a2a_message("Peer", "Message from real peer tool")
    assert result.data["sent"] is True
    assert result.data["dispatch_id"] != result.data["remote_task_id"]
    assert result.data["response_kind"] == "task"
    task = await p.manager.get_task_for_creator(
        result.data["remote_task_id"], PRINCIPAL, recipient_agent_id=p.recipient.did
    )
    assert task.history[0].parts[0].text == "Message from real peer tool"
    assert task.context_id == result.data["context_id"]


async def test_cohosted_message_follows_the_host_base_url_setting(
    env_onboarded_peer,
):
    """A loopback KESTREL_BASE_URL delivers; without it the error names the host."""
    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = env_onboarded_peer
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    result = await feature.send_a2a_message("Peer", "Co-hosted delivery")
    if p.base_url_set == "loopback-base-url":
        assert result.data["sent"] is True
        task = await p.manager.get_task_for_creator(
            result.data["remote_task_id"],
            PRINCIPAL,
            recipient_agent_id=p.recipient.did,
        )
        assert task.history[0].parts[0].text == "Co-hosted delivery"
        return
    assert "_native_a2a_publication" not in vars(p.recipient)
    assert result.data["sent"] is False
    assert result.data["delivery_state"] == "not_submitted"
    assert result.error.startswith(
        "Could not send A2A message: Peer has no published native A2A interface: "
        "this host has no KESTREL_BASE_URL"
    )
    assert await p.sender_manager.outbound_store.list_recent() == []


@pytest.mark.parametrize("publication", [["application/json"]], indirect=True)
@pytest.mark.parametrize("include_message", [False, True])
async def test_task_tool_sends_json_only_skill_input_without_inventing_text(
    local_native_peer, include_message
):
    from google.protobuf.json_format import MessageToDict

    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router, feature._peer_requester = p.directory, p.requester
    feature._own_name = "Sender"
    arguments = {"message": ""} if include_message else {}
    result = await feature.send_a2a_task(
        "Peer", skill_id="ask", parts=[{"data": {"request": "hello"}}],
        **arguments,
    )
    assert result.data and result.data.get("sent") is True, result
    task = await p.manager.get_task_for_creator(
        result.data["remote_task_id"], PRINCIPAL, recipient_agent_id=p.recipient.did
    )
    assert len(task.history[0].parts) == 1
    assert MessageToDict(task.history[0].parts[0]) == {"data": {"request": "hello"}}


@pytest.mark.parametrize("publication", [["application/json"]], indirect=True)
@pytest.mark.parametrize(
    "message,parts",
    [
        ("Retain this text", [{"data": {"request": "hello"}}]),
        ("", None),
        ("   ", [{"data": {"request": "hello"}}]),
    ],
)
async def test_json_only_skill_refuses_incompatible_or_empty_tool_input(
    local_native_peer, message, parts
):
    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router, feature._peer_requester = p.directory, p.requester
    feature._own_name = "Sender"
    result = await feature.send_a2a_task(
        "Peer", message, skill_id="ask", parts=parts
    )
    assert not (result.data and result.data.get("sent"))
    assert not await p.manager.list_tasks(recipient_agent_id=p.recipient.did)


@pytest.mark.parametrize("publication", [["application/json"]], indirect=True)
@pytest.mark.parametrize("protocol", ["JSONRPC", "HTTP+JSON"])
async def test_receiver_enforces_skill_input_modes_for_an_independent_sdk_client(
    local_native_peer, protocol
):
    from kestrel_sdk.native_a2a.client import ClientConfig, ClientFactory
    from kestrel_sdk.native_a2a.utils.errors import ContentTypeNotSupportedError

    from kestrel_sovereign.a2a.extensions import skill_hint_metadata

    p = local_native_peer
    async with p.directory.open_a2a_session(p.requester, p.peer) as session:
        assert list(session.agent_card.skills[0].input_modes) == ["application/json"]
        raw = ClientFactory(ClientConfig(
            httpx_client=session._http, polling=False, streaming=False,
            supported_protocol_bindings=[protocol],
        )).create(session.agent_card, interceptors=[session._signer])
        try:
            request = SendMessageRequest(
                tenant=p.scope.tenant,
                message=new_text_message("Unsupported plain text", role=Role.ROLE_USER),
                metadata=skill_hint_metadata("ask"),
                configuration={"return_immediately": True},
            )
            with pytest.raises(ContentTypeNotSupportedError):
                async with session._network():
                    async for _event in raw.send_message(request):
                        pass
            assert not await p.manager.list_tasks(recipient_agent_id=p.recipient.did)
        finally:
            await raw.close()


async def test_same_host_session_rechecks_sender_directory_before_submission(
    local_native_peer,
):
    from kestrel_sdk.native_a2a.types import Message, Part, Role, SendMessageRequest

    from kestrel_sovereign.features.peers.directory import PeerAccessDeniedError

    p = local_native_peer
    async with p.directory.open_a2a_session(p.requester, p.peer) as session:
        dispatch, wire = await session.reserve(
            SendMessageRequest(
                tenant=p.scope.tenant,
                message=Message(
                    message_id="revoked-hosted-message",
                    role=Role.ROLE_USER,
                    parts=[Part(text="Refuse before submission")],
                ),
                configuration={"return_immediately": True},
            ),
            dispatch_tool="send_a2a_message",
            verb="message",
        )
        p.route_state.allowed = False
        with pytest.raises(PeerAccessDeniedError, match="sender's directory"):
            await session.send(dispatch, wire)
        assert (
            await p.sender_manager.outbound_store.get(dispatch.dispatch_id)
        ).state.value == "not-sent"
        from kestrel_sdk.native_a2a.types import ListTasksRequest

        listed = await p.manager.task_store.list_for_creator(
            ListTasksRequest(tenant=p.scope.tenant),
            creator_agent_id=PRINCIPAL,
            recipient_agent_id=p.recipient.did,
        )
        assert list(listed.tasks) == []


async def test_native_message_tool_reports_lost_ack_as_unknown(local_native_peer):
    from kestrel_sdk.native_a2a.types import ListTasksRequest

    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer

    class LostAcknowledgement:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope.get("method") != "POST":
                return await self.app(scope, receive, send)

            async def withhold_response(_message):
                return None

            await self.app(scope, receive, withhold_response)
            raise RuntimeError("Lost acknowledgement after committed native task")

    p.app.add_middleware(LostAcknowledgement)
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    result = await feature.send_a2a_message(
        "Peer", "Recipient committed, acknowledgement lost"
    )
    assert result.data["sent"] is None
    assert result.data["delivery_state"] == "unknown"
    current = await p.sender_manager.outbound_store.get(result.data["dispatch_id"])
    assert current.state.value == "unknown" and current.remote_task_id is None
    listed = await p.manager.task_store.list_for_creator(
        ListTasksRequest(tenant=p.scope.tenant),
        creator_agent_id=PRINCIPAL,
        recipient_agent_id=p.recipient.did,
    )
    assert len(listed.tasks) == 1


async def test_actual_server_refresh_wires_native_message_tool_and_local_directory(
    local_native_peer,
):
    import httpx

    from kestrel_sovereign import server
    from kestrel_sovereign.a2a.did_registry import HostA2ADidResolver
    from kestrel_sovereign.a2a.inbound_authorization import RecipientA2ASenderAuthorizer
    from kestrel_sovereign.endpoints import models
    from kestrel_sovereign.features.peers.feature import PeersFeature
    from kestrel_sovereign.identity.runtime_identity import AgentIdentity
    from kestrel_sovereign.kestrel_agent import KestrelAgent

    p = local_native_peer
    assert isinstance(p.sender.identity, AgentIdentity)
    p.sender.storage = None
    p.sender._agent_name = "Sender"
    p.sender.get_public_profile = KestrelAgent.get_public_profile.__get__(p.sender)
    p.sender.resolve_effective_name = KestrelAgent.resolve_effective_name.__get__(
        p.sender
    )
    feature = PeersFeature(p.sender)
    feature._own_name = "Sender"
    feature._host_url = "http://local-host.test"
    p.sender.features = {"PeersFeature": feature}
    p.app.state.agent_manager = p.host
    p.app.state.multi_agent_config = SimpleNamespace(
        host=SimpleNamespace(bind="local-host.test", port=8888)
    )
    p.app.routes.extend(models.router.routes)
    router, requester = server._hosted_peer_directory_context(
        p.app, p.sender, manager=p.host
    )
    # Both directory HTTP and peer HTTP explicitly use the actual owned app.
    router._client_factory = lambda **kwargs: httpx.AsyncClient(
        transport=httpx.ASGITransport(p.app), **kwargs
    )
    resolver = HostA2ADidResolver(p.host, recipient=p.sender)
    authorizer = RecipientA2ASenderAuthorizer(p.host, recipient=p.sender)
    async with p.host.a2a_lifecycle_lease():
        p.host.install_a2a_hosted_policy(
            p.sender,
            resolver=resolver.resolve,
            authorizer=authorizer,
            router=router,
            requester=requester,
        )
    result = await feature.send_a2a_message(
        "Live Name", "Through actual server and local directory"
    )
    assert result.data["sent"] is True
    task = await p.manager.get_task_for_creator(
        result.data["remote_task_id"], PRINCIPAL, recipient_agent_id=p.recipient.did
    )
    assert task.history[0].parts[0].text == "Through actual server and local directory"


async def test_native_tool_does_not_report_acknowledged_race_as_not_sent(
    local_native_peer,
):
    from kestrel_sdk.native_a2a.types import ListTasksRequest

    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer

    class ReconciliationWins:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope.get("method") != "POST":
                return await self.app(scope, receive, send)
            frames = []

            async def retain_response(frame):
                frames.append(frame)

            await self.app(scope, receive, retain_response)
            # Another sender-owned observer reconciles after recipient commit,
            # before the original sender receives its acknowledgement.
            row = await p.backend.fetch_one(
                "SELECT dispatch_id FROM a2a_outbound_dispatches WHERE sender_id = ? AND sender_tenant = ?",
                (PRINCIPAL, "sender-tenant"),
            )
            store = p.sender_manager.outbound_store
            submitting = await store.get(row[0])
            unknown = await store.mark_unknown(
                submitting, operation_id="reader-observed-uncertainty"
            )
            listed = await p.manager.task_store.list_for_creator(
                ListTasksRequest(tenant=p.scope.tenant),
                creator_agent_id=PRINCIPAL,
                recipient_agent_id=p.recipient.did,
            )
            assert await store.reconcile(
                unknown, list(listed.tasks), operation_id="read-witness"
            )
            for frame in frames:
                await send(frame)

    p.app.add_middleware(ReconciliationWins)
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    result = await feature.send_a2a_message(
        "Peer", "Acknowledged by the independent reader"
    )
    assert result.data["sent"] is True
    assert result.data["delivery_state"] == "acknowledged"
    assert result.data["remote_task_id"]


@pytest.mark.parametrize(
    "fault",
    [
        "sender-policy",
        "recipient-policy",
        "sender-identity",
        "recipient-identity",
        "sender-store",
    ],
)
async def test_same_host_session_cannot_spend_a_replaced_generation(
    local_native_peer, fault
):
    from kestrel_sdk.native_a2a.types import Message, Part, Role, SendMessageRequest

    from kestrel_sovereign.a2a.stores.unified.task_store import TaskStore
    from kestrel_sovereign.features.peers.directory import PeerAccessDeniedError
    from kestrel_sovereign.identity.runtime_identity import AgentIdentity

    p = local_native_peer
    async with p.directory.open_a2a_session(p.requester, p.peer) as session:
        dispatch, wire = await session.reserve(
            SendMessageRequest(
                tenant=p.scope.tenant,
                message=Message(
                    message_id="generation-message",
                    role=Role.ROLE_USER,
                    parts=[Part(text="Do not submit after replacement")],
                ),
                configuration={"return_immediately": True},
            ),
            dispatch_tool="send_a2a_message",
            verb="message",
        )
        async with p.host.a2a_lifecycle_lease():
            selected = p.sender if fault.startswith("sender") else p.recipient
            if fault.endswith("policy"):
                old = p.host.a2a_hosted_policy_for(selected)
                p.host.install_a2a_hosted_policy(
                    selected,
                    resolver=old.resolver,
                    authorizer=old.authorizer,
                    router=old.router,
                    requester=old.requester,
                )
            elif fault.endswith("identity"):
                old = selected.identity
                selected.identity = AgentIdentity(
                    hybrid_keypair=old.hybrid_keypair,
                    new_did=old.signing_did,
                    new_verification_methods=old.new_verification_methods,
                )
            else:
                p.sender_manager.task_store = TaskStore(
                    p.backend,
                    scope=NativeRecipientScope(PRINCIPAL, "other-tenant"),
                    owns_backend=False,
                )
        with pytest.raises(
            PeerAccessDeniedError, match="registration or identity changed"
        ):
            await session.send(dispatch, wire)
        assert (
            await p.sender_manager.outbound_store.get(dispatch.dispatch_id)
        ).state.value == "not-sent"


async def test_native_message_tool_audit_lists_immutable_dispatch_and_remote_id(
    local_native_peer,
):
    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    sent = await feature.send_a2a_message("Peer", "Native audit visibility")
    listed = await feature.list_outbound_a2a_tasks(recipient="Peer")
    assert listed.data["count"] == 1
    row = listed.data["rows"][0]
    assert row["dispatch_id"] == sent.data["dispatch_id"]
    assert row["remote_task_id"] == sent.data["remote_task_id"]
    assert row["sender_tenant"] == "sender-tenant" and row["tenant"] == p.scope.tenant
    assert row["state"] == "acknowledged" and row["verb"] == "message"
    assert "Native audit visibility" not in str(row)


async def test_native_outbound_audit_tool_pages_by_before_cursor(local_native_peer):
    """#3838: a reader walks the whole audit through the tool, not one page."""
    from kestrel_sdk.tools.result import ToolResultStatus

    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    sent = [
        (await feature.send_a2a_message("Peer", f"audit page {n}")).data["dispatch_id"]
        for n in range(3)
    ]
    first = await feature.list_outbound_a2a_tasks(limit=2, recipient="Peer")
    rest = await feature.list_outbound_a2a_tasks(
        limit=2, recipient="Peer", before=first.data["rows"][-1]["dispatch_id"]
    )
    walked = [row["dispatch_id"] for row in first.data["rows"] + rest.data["rows"]]
    assert first.data["count"] == 2 and rest.data["count"] == 1
    assert sorted(walked) == sorted(sent) and len(set(walked)) == 3
    refused = await feature.list_outbound_a2a_tasks(before="no-such-dispatch")
    assert refused.status is ToolResultStatus.ERROR
    assert "cursor names no dispatch" in refused.error


async def test_native_message_audit_refuses_another_local_tenant_store(
    local_native_peer,
):
    from kestrel_sovereign.a2a.stores.unified.outbound_store import OutboundStore
    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    p.sender_manager.outbound_store = OutboundStore(
        p.backend, sender_scope=NativeRecipientScope(PRINCIPAL, "other-tenant")
    )
    feature = PeersFeature(p.sender)
    result = await feature.list_outbound_a2a_tasks()
    assert result.data == {"rows": [], "count": 0}
    assert "different local actor, tenant or primary backend" in result.error


async def test_host_session_refuses_wrong_sender_tenant_before_any_sdk_request(
    local_native_peer,
):
    from kestrel_sovereign.a2a.stores.unified.outbound_store import OutboundStore
    from kestrel_sovereign.features.peers.directory import PeerAccessDeniedError

    p = local_native_peer
    p.sender_manager.outbound_store = OutboundStore(
        p.backend, sender_scope=NativeRecipientScope(PRINCIPAL, "other-tenant")
    )
    with pytest.raises(
        PeerAccessDeniedError, match="different local actor, tenant or primary backend"
    ):
        async with p.directory.open_a2a_session(p.requester, p.peer):
            pytest.fail("A foreign sender ledger cannot open a native session")


async def test_tracked_task_tool_uses_native_input_parts_and_advisory_hint(
    local_native_peer,
):
    from google.protobuf.json_format import MessageToDict

    from kestrel_sovereign.a2a.extensions import SKILL_HINT_URI
    from kestrel_sovereign.features.peers.feature import PeersFeature
    from kestrel_sovereign.features.tasks.feature import TaskFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    result = await feature.send_a2a_task(
        "Peer",
        "Read the plan and memory reference",
        skill_id="ask",
        parts=[
            {"text": "Full plan", "filename": "plan.txt"},
            {"data": {"ref_type": "memory", "id": "memory-42", "flags": [False, None]}},
        ],
    )
    assert result.data["sent"] is True and result.data["state"] == "submitted"
    assert result.data["dispatch_id"] != result.data["remote_task_id"]
    task = await p.manager.get_task_for_creator(
        result.data["remote_task_id"], PRINCIPAL, recipient_agent_id=p.recipient.did
    )
    assert not task.artifacts, "Input handoffs are Message Parts; Artifacts are outputs"
    assert [part.WhichOneof("content") for part in task.history[0].parts] == [
        "text",
        "text",
        "data",
    ]
    assert MessageToDict(task.metadata)[SKILL_HINT_URI] == {
        "version": 1,
        "skill_id": "ask",
    }
    inbox = TaskFeature(p.recipient)
    inbox.set_task_manager(p.recipient.task_manager)
    inspected = await inbox._get_task_status_data(task.id)
    assert inspected["ok"] and inspected["skill_hint"] == "ask"
    assert inspected["request"]["parts"][1] == {
        "text": "Full plan",
        "filename": "plan.txt",
    }
    assert inspected["request"]["parts"][2]["data"] == {
        "ref_type": "memory",
        "id": "memory-42",
        "flags": [False, None],
    }
    assert "metadata" not in inspected, (
        "Internal execution metadata is not inbox presentation"
    )


@pytest.mark.parametrize(
    "parts",
    [
        "legacy-json-string",
        [{"type": "text", "text": "draft"}],
        [False],
        [{"data": {}, "text": "two contents"}],
    ],
)
async def test_tracked_task_tool_refuses_draft_or_malformed_parts_before_reservation(
    local_native_peer, parts
):
    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    result = await feature.send_a2a_task(
        "Peer", "Bad parts must not dispatch", parts=parts
    )
    assert result.status.value == "error"
    assert not await p.sender_manager.outbound_store.list_recent()


async def test_tracked_task_unknown_advisory_skill_cannot_select_execution(
    local_native_peer,
):
    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    result = await feature.send_a2a_task(
        "Peer", "Unknown published skill", skill_id="operator.shell"
    )
    assert result.data["sent"] is False
    assert result.data["delivery_state"] == "not_submitted"
    assert not await p.sender_manager.outbound_store.list_recent()


async def test_native_result_and_public_cancel_use_local_dispatch_handle(
    local_native_peer,
):
    from kestrel_sovereign.features.peers.feature import PeersFeature
    from kestrel_sovereign.features.tasks.feature import TaskFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    p.sender.features = {"peers": feature}
    task_feature = TaskFeature(p.sender)
    task_feature.set_task_manager(p.sender_manager)
    sent = await feature.send_a2a_task("Peer", "Tracked native assignment")
    dispatch_id = sent.data["dispatch_id"]
    remote_id = sent.data["remote_task_id"]
    read = await feature.get_peer_task_result(dispatch_id)
    assert read.data["task"]["id"] == remote_id
    assert read.data["task"]["status"]["state"] == "TASK_STATE_SUBMITTED"
    # A recipient's remote ID never grants the sender a route to cancel it.
    refused = await task_feature.cancel_task(remote_id)
    assert refused.status.value == "error"
    canceled = await task_feature.cancel_task(
        dispatch_id, reason="Assignment withdrawn"
    )
    assert canceled.data["cancellation_confirmed"] is True
    assert canceled.data["remote_task_id"] == remote_id
    read = await feature.get_peer_task_result(dispatch_id)
    assert read.data["state"] == "canceled"
    assert read.data["task"]["status"]["state"] == "TASK_STATE_CANCELED"
    row = await p.sender_manager.outbound_store.get(dispatch_id)
    assert row.remote_task_id == remote_id and row.cancel_state.value == "complete"
    # Repeated cancellation is a read of the retained terminal task, never a replay.
    confirmed = await task_feature.cancel_task(dispatch_id)
    assert confirmed.data["cancellation_confirmed"] is True


async def test_native_retained_tool_cannot_retarget_a_revoked_peer(local_native_peer):
    from kestrel_sdk.native_a2a.types import TaskState

    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    sent = await feature.send_a2a_task("Peer", "Retained authorization")
    row = await p.sender_manager.outbound_store.get(sent.data["dispatch_id"])
    p.route_state.allowed = False
    read = await feature.get_peer_task_result(row.dispatch_id)
    cancel = await feature.cancel_outbound_task(row.dispatch_id)
    assert read.status.value == cancel.status.value == "error"
    assert await p.sender_manager.outbound_store.get(row.dispatch_id) == row
    task = await p.manager.get_task_for_creator(
        row.remote_task_id, PRINCIPAL, recipient_agent_id=p.recipient.did
    )
    assert task.status.state == TaskState.TASK_STATE_SUBMITTED


async def test_synchronous_ask_uses_native_blocking_send_and_recipient_response(
    local_native_peer,
    monkeypatch,
):
    from kestrel_sovereign.a2a.request_handler import NativeA2ARequestHandler
    from kestrel_sovereign.features.peers.feature import PeersFeature
    from kestrel_sovereign.features.tasks.feature import TaskFeature

    p = local_native_peer
    native_flags = []
    native_send = NativeA2ARequestHandler.on_message_send

    async def observe_native_send(handler, params, context):
        native_flags.append(params.configuration.return_immediately)
        return await native_send(handler, params, context)

    monkeypatch.setattr(NativeA2ARequestHandler, "on_message_send", observe_native_send)
    submitted = asyncio.Event()
    received = []
    original = p.manager._on_task_submitted

    def announce(snapshot):
        if original is not None:
            original(snapshot)
        received.append(snapshot)
        submitted.set()

    p.manager._on_task_submitted = announce
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    inbox = TaskFeature(p.recipient)
    inbox.set_task_manager(p.manager)
    asking = asyncio.create_task(
        feature.ask_agent("Peer", "Synchronous native question")
    )
    try:
        await asyncio.wait_for(submitted.wait(), 5)
        assert native_flags == [False], "The SDK must send a blocking native request"
        assert not asking.done(), (
            "Native blocking send waits for a terminal/interrupted task"
        )
        task = received[0].task
        answered = await inbox.respond_to_a2a_task(task.id, "Native peer answer")
        assert answered.data["state"] == "completed"
        result = await asyncio.wait_for(asking, 5)
        assert result.data["response"] == "Native peer answer"
        assert result.data["state"] == "completed"
        assert result.data["native_response"]["id"] == task.id
        retained = await p.sender_manager.outbound_store.get(result.data["dispatch_id"])
        assert retained.remote_task_id == task.id and retained.state.value == "complete"
    finally:
        if not asking.done():
            asking.cancel()
        await asyncio.gather(asking, return_exceptions=True)


async def test_native_cancellation_reports_a_durably_acknowledged_race_as_confirmed(
    local_native_peer, monkeypatch
):
    from kestrel_sovereign.a2a.stores.unified.outbound_store import (
        OutboundDispatchConflict,
    )
    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    sent = await feature.send_a2a_task("Peer", "Retain the cancellation receipt")
    store = p.sender_manager.outbound_store
    original = store.acknowledge

    async def lose_ack_after_commit(dispatch, response, **kwargs):
        committed = await original(dispatch, response, **kwargs)
        assert committed is not None and committed.remote_task_state == "canceled"
        raise OutboundDispatchConflict(
            "A cancellation acknowledgement raced its durable commit"
        )

    monkeypatch.setattr(store, "acknowledge", lose_ack_after_commit)
    result = await feature.cancel_outbound_task(sent.data["dispatch_id"])
    assert result.data["cancellation_confirmed"] is True
    assert result.data["remote_task_id"] == sent.data["remote_task_id"]


async def test_native_question_requires_pre_dispatch_intent_and_correlates_recipient_answer(
    local_native_peer,
):
    from datetime import UTC, datetime, timedelta
    from uuid import uuid4

    from kestrel_sdk.native_a2a.types import Message, Part, Role, SendMessageRequest
    from google.protobuf.json_format import MessageToDict

    from kestrel_sovereign.a2a.extensions import (
        QUESTION_CORRELATION_URI,
        question_correlation_metadata,
    )
    from kestrel_sovereign.a2a.stores.unified.question_store import QuestionConflict
    from kestrel_sovereign.features.tasks.feature import TaskFeature

    p = local_native_peer
    questions = p.sender_manager.questions_for_actor(PRINCIPAL)
    question_id = uuid4().hex
    async with p.directory.open_a2a_session(p.requester, p.peer) as session:
        params = SendMessageRequest(
            tenant=p.scope.tenant,
            metadata=question_correlation_metadata("question", question_id),
            message=Message(
                message_id=uuid4().hex,
                role=Role.ROLE_USER,
                parts=[Part(text="A native correlated question")],
            ),
            configuration={"return_immediately": True},
        )
        dispatch, wire = await session.reserve(
            params, dispatch_tool="send_a2a_question", verb="question"
        )
        with pytest.raises(
            QuestionConflict, match="current sender-owned peer dispatch"
        ):
            await session.send(dispatch, wire)
        assert (
            await p.sender_manager.outbound_store.get(dispatch.dispatch_id)
        ).state.value == "not-sent"
        # A refused attempt is retained as non-delivery. New intent uses a
        # distinct attempt rather than reopening its consumed reservation.
        params.message.message_id = uuid4().hex
        dispatch, wire = await session.reserve(
            params, dispatch_tool="send_a2a_question", verb="question"
        )
        question = await questions.reserve(
            dispatch,
            wire,
            origin_turn_id="origin-turn",
            origin_session_id="local-chat-session",
            deadline=datetime.now(UTC) + timedelta(seconds=60),
        )
        sent = await session.send(dispatch, wire)
        inbox = TaskFeature(p.recipient)
        inbox.set_task_manager(p.manager)
        result = await inbox.respond_to_a2a_task(
            sent.response.id, "The correlated native answer"
        )
        assert result.data["state"] == "completed"
        observed = await session.get_task(sent.dispatch)
        assert MessageToDict(observed.response.status.message.metadata)[
            QUESTION_CORRELATION_URI
        ] == {"version": 1, "kind": "answer", "question_id": question_id}
        settled = await questions.get(question_id)
        assert settled.status == "RESOLVED"
        assert await questions.retained_response(observed.dispatch) == observed.response
        assert (
            await questions.record_answer(
                question_id, observed.dispatch, observed.response
            )
            == settled
        )
        wake = (await questions.pending_wakes())[0]
        import json

        payload = json.loads(wake.payload_json)
        assert payload["origin_session_id"] == "local-chat-session"
        assert payload["reply_text"] == "The correlated native answer"
        assert question.dispatch_id != sent.response.id


async def test_native_question_deadline_is_rechecked_at_actual_http_dispatch(
    local_native_peer,
):
    from datetime import UTC, datetime, timedelta
    from uuid import uuid4

    from kestrel_sdk.native_a2a.types import ListTasksRequest, Message, Part, Role, SendMessageRequest

    from kestrel_sovereign.a2a.extensions import question_correlation_metadata
    from kestrel_sovereign.a2a.stores.unified.question_store import QuestionConflict

    p = local_native_peer
    questions = p.sender_manager.questions_for_actor(PRINCIPAL)
    deadline = datetime.now(UTC) + timedelta(seconds=60)
    async with p.directory.open_a2a_session(p.requester, p.peer) as session:
        params = SendMessageRequest(
            tenant=p.scope.tenant,
            metadata=question_correlation_metadata("question", uuid4().hex),
            message=Message(
                message_id=uuid4().hex,
                role=Role.ROLE_USER,
                parts=[Part(text="Expire before native admission")],
            ),
            configuration={"return_immediately": True},
        )
        dispatch, wire = await session.reserve(
            params, dispatch_tool="send_a2a_question", verb="question"
        )
        await questions.reserve(
            dispatch,
            wire,
            origin_turn_id="turn",
            origin_session_id="chat",
            deadline=deadline,
        )

        async def deadline_passes(_request):
            questions._clock = lambda: deadline + timedelta(seconds=1)

        session._http.event_hooks["request"].append(deadline_passes)
        with pytest.raises(QuestionConflict, match="no longer live"):
            await session.send(dispatch, wire)
        assert (
            await p.sender_manager.outbound_store.get(dispatch.dispatch_id)
        ).state.value == "not-sent"
        tasks = await p.manager.task_store.list_for_creator(
            ListTasksRequest(tenant=p.scope.tenant),
            creator_agent_id=PRINCIPAL,
            recipient_agent_id=p.recipient.did,
        )
        assert not tasks.tasks


async def test_unsolicited_answer_request_cannot_create_a_native_task_or_wake(
    local_native_peer,
):
    from uuid import uuid4

    from kestrel_sdk.native_a2a.types import ListTasksRequest, Message, Part, Role, SendMessageRequest
    from kestrel_sdk.native_a2a.utils.errors import InvalidParamsError

    from kestrel_sovereign.a2a.extensions import question_correlation_metadata

    p = local_native_peer
    async with p.directory.open_a2a_session(p.requester, p.peer) as session:
        params = SendMessageRequest(
            tenant=p.scope.tenant,
            metadata=question_correlation_metadata("answer", "somebody-elses-question"),
            message=Message(
                message_id=uuid4().hex,
                role=Role.ROLE_USER,
                parts=[Part(text="Forged standalone answer")],
            ),
            configuration={"return_immediately": True},
        )
        # An external standards client need not use Kestrel's sender ledger.
        # Exercise the server's own check through the actual official SDK client.
        with pytest.raises(InvalidParamsError, match="original task response"):
            async with session._network():
                async for _ in session._client.send_message(params):
                    pytest.fail("An unsolicited answer cannot be admitted")
    tasks = await p.manager.task_store.list_for_creator(
        ListTasksRequest(tenant=p.scope.tenant),
        creator_agent_id=PRINCIPAL,
        recipient_agent_id=p.recipient.did,
    )
    assert not tasks.tasks and not await p.sender_manager.question_store.pending_wakes()


async def test_committed_dispatch_label_cannot_bypass_actual_question_intent(
    local_native_peer,
):
    from uuid import uuid4

    from kestrel_sdk.native_a2a.types import ListTasksRequest, Message, Part, Role, SendMessageRequest

    from kestrel_sovereign.a2a.extensions import question_correlation_metadata
    from kestrel_sovereign.a2a.native_client import NativePeerProtocolError

    p = local_native_peer
    async with p.directory.open_a2a_session(p.requester, p.peer) as session:
        params = SendMessageRequest(
            tenant=p.scope.tenant,
            metadata=question_correlation_metadata("question", uuid4().hex),
            message=Message(
                message_id=uuid4().hex,
                role=Role.ROLE_USER,
                parts=[Part(text="A label cannot bypass correlation")],
            ),
            configuration={"return_immediately": True},
        )
        interface = next(
            item
            for item in session.agent_card.supported_interfaces
            if item.protocol_binding == "JSONRPC"
        )
        dispatch = await p.sender_manager.outbound_store.reserve(
            uuid4().hex,
            params,
            recipient=session.recipient_scope,
            signing_did=p.recipient.identity.signing_did,
            interface=interface,
            dispatch_tool="send_a2a_message",
            verb="message",
        )
        with pytest.raises(NativePeerProtocolError, match="correlation contract"):
            await session.send(dispatch, params)
        assert (
            await p.sender_manager.outbound_store.get(dispatch.dispatch_id) == dispatch
        )
    tasks = await p.manager.task_store.list_for_creator(
        ListTasksRequest(tenant=p.scope.tenant),
        creator_agent_id=PRINCIPAL,
        recipient_agent_id=p.recipient.did,
    )
    assert not tasks.tasks


async def test_actual_host_middlewares_preserve_published_native_routes(
    local_native_peer, monkeypatch
):
    from kestrel_sovereign import server
    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    monkeypatch.setattr(server, "app", p.app)
    p.app.add_middleware(server.MultiAgentAgentRoutingMiddleware)
    p.app.middleware("http")(server.agent_routing_middleware)
    p.app.middleware("http")(server.auth_middleware)
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    result = await feature.send_a2a_message(
        "Peer", "Use the actual host middleware stack"
    )
    assert result.data["sent"] is True
    task = await p.manager.get_task_for_creator(
        result.data["remote_task_id"], PRINCIPAL, recipient_agent_id=p.recipient.did
    )
    assert task.history[0].parts[0].text == "Use the actual host middleware stack"


async def test_network_discovery_and_recipient_admission_do_not_inherit_sender_context(
    local_native_peer,
):
    import contextvars

    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    marker = contextvars.ContextVar("native_sender_turn_marker", default=None)
    observed = []

    class PublicProfileStorage:
        async def get_node(self, _agent_id):
            observed.append(("public-profile", marker.get()))
            return SimpleNamespace(properties={"description": "Public native profile"})

    p.recipient.storage = PublicProfileStorage()
    p.manager._on_task_submitted = lambda _snapshot: observed.append(
        ("recipient-admission", marker.get())
    )
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    token = marker.set("sender's original turn context")
    try:
        result = await feature.send_a2a_message(
            "Peer", "Recipient work owns its own request context"
        )
        assert marker.get() == "sender's original turn context"
    finally:
        marker.reset(token)
    assert result.data["sent"] is True
    assert {kind for kind, _ in observed} == {"public-profile", "recipient-admission"}
    assert all(value is None for _, value in observed)


@pytest.mark.parametrize("discovery_delay", [0.0, 0.2])
async def test_blocking_peer_timeout_retires_http_subscription_without_replaying_task(
    local_native_peer, monkeypatch, discovery_delay,
):
    import httpx
    from kestrel_sdk.native_a2a.types import ListTasksRequest

    from kestrel_sovereign.a2a.native_publication import open_hosted_native_peer_session
    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    if discovery_delay:
        original_profile = p.recipient.get_public_profile

        async def delayed_profile(*args, **kwargs):
            await asyncio.sleep(discovery_delay)
            return await original_profile(*args, **kwargs)

        monkeypatch.setattr(p.recipient, "get_public_profile", delayed_profile)

    timed_task_ids = []

    async def arm_subscription_timeout(request):
        if request.method != "POST":
            return

        async def trace(name, info):
            if name != "http11.receive_response_headers.started":
                return
            # Time out the unanswered blocking response, not card discovery,
            # signing or database admission. The actual HTTP read still owns
            # and raises the timeout after the recipient opened its stream.
            while not p.manager._subscribers:
                await asyncio.sleep(0.001)
            timed_task_ids.extend(p.manager._subscribers)
            info["request"].extensions["timeout"]["read"] = 0.1

        request.extensions["trace"] = trace

    @asynccontextmanager
    async def timed_session(selected, peer):
        async with open_hosted_native_peer_session(
            p.app,
            p.host,
            sender=p.sender,
            requester=selected,
            peer=peer,
            timeout=httpx.Timeout(10),
        ) as session:
            session._http.event_hooks["request"].append(arm_subscription_timeout)
            yield session

    p.directory.open_a2a_session = timed_session
    feature = PeersFeature(p.sender)
    feature._peer_router = p.directory
    feature._peer_requester = p.requester
    feature._own_name = "Sender"
    result = await asyncio.wait_for(
        feature.ask_agent("Peer", "An unanswered blocking native ask"), 5
    )
    assert result.data["sent"] is None and result.data["delivery_state"] == "unknown"
    assert len(timed_task_ids) == 1, "One admitted subscription must own the timeout"
    async with asyncio.timeout(5):
        while p.manager._subscribers:
            await asyncio.sleep(0.001)
    rows = await p.sender_manager.outbound_store.list_recent()
    assert len(rows) == 1 and rows[0].state.value == "unknown"
    tasks = await p.manager.task_store.list_for_creator(
        ListTasksRequest(tenant=p.scope.tenant),
        creator_agent_id=PRINCIPAL,
        recipient_agent_id=p.recipient.did,
    )
    assert (
        len(tasks.tasks) == 1
        and tasks.tasks[0].id == timed_task_ids[0]
        and tasks.tasks[0].status.state
        == __import__(
            "kestrel_sdk.native_a2a.types", fromlist=["TaskState"]
        ).TaskState.TASK_STATE_SUBMITTED
    )


@pytest.fixture(params=["ordinary", "connection-winner"])
def native_question_shutdown(request):
    """Exercise the actual feature stop alongside Happy Eyeballs cancellation.

    AnyIO cancels its connection task group after a real TCP attempt wins.
    Release that original connection immediately before feature shutdown so
    its housekeeping and our native cancellation reach the same reader.
    """
    if request.param == "ordinary":
        async def stop(feature):
            await feature.shutdown()

        yield stop
        return

    from anyio._backends._asyncio import AsyncIOBackend

    from kestrel_sovereign.a2a.question_supervisor import NativeQuestionSupervisor
    from kestrel_sovereign.execution_custody import close_native_execution_stream

    native_connect = AsyncIOBackend.connect_tcp
    native_read = NativeQuestionSupervisor._read_pass
    reading = contextvars.ContextVar("native_question_connection_attempt", default=False)
    connected, release = asyncio.Event(), asyncio.Event()
    held = False
    stopping = False
    resumed_reads = []

    async def read(supervisor, *args, **kwargs):
        if stopping:
            # Cleanup of a failed regression still joins the ORIGINAL reader.
            # A second cancel is test cleanup, never the production stop policy.
            resumed_reads.append(asyncio.current_task())
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
        token = reading.set(True)
        try:
            return await native_read(supervisor, *args, **kwargs)
        finally:
            reading.reset(token)

    async def connect(cls, *args, **kwargs):
        nonlocal held
        stream = await native_connect(*args, **kwargs)
        if reading.get() and not held:
            held = True
            connected.set()
            try:
                await release.wait()
            except BaseException:
                await close_native_execution_stream(stream)
                raise
        return stream

    async def stop(feature):
        nonlocal stopping
        async with asyncio.timeout(5):
            await connected.wait()
        stopping = True
        release.set()
        try:
            await feature.shutdown()
        finally:
            stopping = False
        assert not resumed_reads, (
            "Native question reader lost feature shutdown cancellation during "
            "TCP connection completion and started another recovery pass"
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(NativeQuestionSupervisor, "_read_pass", read)
        patch.setattr(AsyncIOBackend, "connect_tcp", classmethod(connect))
        try:
            yield stop
        finally:
            release.set()


async def test_public_question_tool_uses_native_intent_and_restarts_without_legacy_rows(
    local_native_peer, monkeypatch, native_question_shutdown
):
    from google.protobuf.json_format import MessageToDict

    from kestrel_sovereign.a2a.extensions import QUESTION_CORRELATION_URI
    from kestrel_sovereign.features.peers.feature import PeersFeature
    from tests.unit.test_a2a_native_question_supervisor import dispatcher_for

    p = local_native_peer
    state = SimpleNamespace(backend=p.backend, store=p.sender_manager.question_store)
    agent, dispatcher = await dispatcher_for(state)
    p.sender.dispatcher = dispatcher
    p.sender._track_background_task = agent._track_background_task
    p.sender.get_current_turn_id = lambda: "asking-turn"
    p.sender.get_turn_bound_session_id = lambda: "asking-session"
    monkeypatch.setenv("KESTREL_A2A_QUESTION_POLL_SECONDS", "0.01")

    def feature():
        result = PeersFeature(p.sender)
        result._peer_router = p.directory
        result._peer_requester = p.requester
        result._own_name = "Sender"
        return result

    first = feature()
    second = None
    try:
        await first.post_all_features_loaded(p.sender)
        result = await first.send_a2a_question(
            "Peer",
            "Native question through the public tool",
            parts=[{"data": {"value": 42}}],
        )
        assert result.data["sent"] is True and result.data["awaiting_reply"]
        question = await state.store.get(result.data["question_id"])
        assert question.dispatch_id == result.data["dispatch_id"]
        assert (question.origin_turn_id, question.origin_session_id) == (
            "asking-turn",
            "asking-session",
        )
        task = await p.manager.get_task_for_creator(
            result.data["remote_task_id"], PRINCIPAL, recipient_agent_id=p.recipient.did
        )
        assert (
            MessageToDict(task.metadata)[QUESTION_CORRELATION_URI]["question_id"]
            == question.question_id
        )
        assert MessageToDict(task.history[0].parts[1])["data"] == {"value": 42}
        assert not await p.backend.table_exists("a2a_outbound_tasks")
        await native_question_shutdown(first)
        # No in-memory subscriber or caller turn survives the feature restart.
        await p.manager.complete_task(
            task.id, "The native answer", recipient_agent_id=p.recipient.did
        )
        second = feature()
        await second.post_all_features_loaded(p.sender)
        async with asyncio.timeout(5):
            while (
                not (await state.store.get(question.question_id)).receiver_settled
                or await state.store.pending_wakes()
            ):
                await asyncio.sleep(0.01)
        assert (
            await p.backend.fetch_one(
                "SELECT COUNT(*) FROM durable_signal_events WHERE source = ?",
                ("a2a.question_answered",),
            )
        )[0] == 1
        assert (
            await p.sender_manager.outbound_store.get(question.dispatch_id)
        ).remote_task_state == "completed"
    finally:
        await first.shutdown()
        if second is not None:
            await second.shutdown()
        await dispatcher.shutdown_durable_delivery()
        await asyncio.gather(*agent.tasks, return_exceptions=True)


async def test_peer_session_allows_queued_topology_writer_before_card_discovery(
    local_native_peer, monkeypatch
):
    p = local_native_peer
    directory_entered = asyncio.Event()
    release_directory = asyncio.Event()
    writer_finished = asyncio.Event()
    original = p.directory.resolve_peer_by_agent_id
    calls = 0

    async def paused_directory(requester, agent_id):
        nonlocal calls
        calls += 1
        if calls == 1:
            directory_entered.set()
            await release_directory.wait()
        return await original(requester, agent_id)

    monkeypatch.setattr(p.directory, "resolve_peer_by_agent_id", paused_directory)

    async def open_session():
        async with p.directory.open_a2a_session(p.requester, p.peer) as session:
            assert session.recipient_scope.recipient_id == p.recipient.did

    async def mutate_topology():
        async with p.host.a2a_lifecycle_lease():
            writer_finished.set()

    opening = asyncio.create_task(open_session())
    writer = None
    try:
        async with asyncio.timeout(5):
            await directory_entered.wait()
            writer = asyncio.create_task(mutate_topology())
            while not p.host._a2a_lifecycle_lock._waiting_writers:
                await asyncio.sleep(0)
            assert not writer_finished.is_set()
            release_directory.set()
            await opening
            await writer
        assert writer_finished.is_set()
    finally:
        release_directory.set()
        for task in (opening, writer):
            if task is not None and not task.done():
                task.cancel()
        await asyncio.gather(
            *(task for task in (opening, writer) if task is not None),
            return_exceptions=True,
        )


async def test_dead_question_resident_refuses_new_sends_before_delivery(
    local_native_peer, monkeypatch,
):
    from kestrel_sdk.tools.result import ToolResultStatus

    from kestrel_sovereign.features.peers.feature import PeersFeature
    from tests.unit.test_a2a_native_question_supervisor import dispatcher_for

    p = local_native_peer
    monkeypatch.setenv("KESTREL_A2A_QUESTION_DATABASE_RETRY_ATTEMPTS", "7")
    state = SimpleNamespace(backend=p.backend, store=p.sender_manager.question_store)
    agent, dispatcher = await dispatcher_for(state)
    p.sender.dispatcher = dispatcher
    p.sender._track_background_task = agent._track_background_task
    p.sender.get_current_turn_id = lambda: "turn"
    feature = PeersFeature(p.sender)
    feature._peer_router, feature._peer_requester = p.directory, p.requester
    feature._own_name = "Sender"
    try:
        await feature.post_all_features_loaded(p.sender)
        owner = feature._question_supervisor_task
        assert feature._question_supervisor.database_retry_policy.max_attempts == 7
        owner.cancel()
        await asyncio.gather(owner, return_exceptions=True)
        result = await feature.send_a2a_question(
            "Peer", "Refuse if resident recovery failed"
        )
        assert result.status is ToolResultStatus.ERROR
        assert "recovery is not running" in result.error
        assert await p.sender_manager.outbound_store.list_recent() == []
    finally:
        await feature.shutdown()
        await dispatcher.shutdown_durable_delivery()
        await asyncio.gather(*agent.tasks, return_exceptions=True)


@asynccontextmanager
async def native_question_cleanup_errors():
    """Keep native originals while letting pytest retire every other fixture."""
    try:
        yield
    except (asyncio.CancelledError, BaseExceptionGroup) as error:
        raise AssertionError("Native question fixture retained shutdown control") from error


@pytest_asyncio.fixture
async def native_question_peer(local_native_peer):
    from kestrel_sovereign.features.peers.feature import PeersFeature
    from tests.unit.test_a2a_native_question_supervisor import dispatcher_for

    p = local_native_peer
    signal_agent, dispatcher = await dispatcher_for(
        SimpleNamespace(backend=p.backend, store=p.sender_manager.question_store)
    )
    p.sender.dispatcher = dispatcher
    p.sender._track_background_task = signal_agent._track_background_task
    p.sender.get_current_turn_id = lambda: "asking-turn"
    p.sender.get_turn_bound_session_id = lambda: "asking-session"
    feature = PeersFeature(p.sender)
    feature._peer_router, feature._peer_requester = p.directory, p.requester
    feature._own_name = "Sender"
    quiescing = False
    active_passes = set()
    changed, parked = asyncio.Event(), asyncio.Event()

    def retain_pass(operation):
        async def observed(*args, **kwargs):
            if quiescing:
                await parked.wait()
            owner = asyncio.current_task()
            active_passes.add(owner)
            try:
                return await operation(*args, **kwargs)
            finally:
                active_passes.remove(owner)
                changed.set()

        return observed

    async def stop_supervisor():
        nonlocal quiescing
        # Functional fixture cleanup starts between original observation
        # passes, after their real SQL/native acknowledgements. Both resident
        # loops still run concurrently during the test itself.
        quiescing = True
        async with asyncio.timeout(5):
            while active_passes:
                changed.clear()
                await changed.wait()
        await feature._cancel_owned_background_tasks()

    try:
        await feature.post_all_features_loaded(p.sender)
        supervisor = feature._question_supervisor
        supervisor._read_pass = retain_pass(supervisor._read_pass)
        supervisor._deadline_iteration = retain_pass(supervisor._deadline_iteration)
        yield SimpleNamespace(
            **vars(p), feature=feature, dispatcher=dispatcher,
            stop_supervisor=stop_supervisor,
        )
    finally:
        async def join_signal_tasks():
            await asyncio.gather(*signal_agent.tasks, return_exceptions=True)

        async with native_question_cleanup_errors():
            async with AsyncExitStack() as cleanup:
                cleanup.push_async_callback(join_signal_tasks)
                cleanup.push_async_callback(dispatcher.shutdown_durable_delivery)
                cleanup.push_async_callback(feature.shutdown)
                cleanup.push_async_callback(stop_supervisor)


@pytest.mark.parametrize("phase", ["read", "deadline"])
async def test_native_question_fixture_joins_original_observation_before_stop(
    native_question_peer, monkeypatch, phase,
):
    from kestrel_sovereign._async_ownership import await_owned_task, create_owned_task

    p = native_question_peer
    supervisor = p.feature._question_supervisor
    unsettled = supervisor.store.unsettled
    entered, release = asyncio.Event(), asyncio.Event()
    readers = set()

    async def retain_original_read():
        rows = await unsettled()  # Real primary-ledger SQL, never a fake read.
        # Select the actual resident loop for fault scheduling, not authority.
        index = 0 if phase == "read" else 1
        if asyncio.current_task().get_name() != f"native-question-service:{index}":
            return rows
        readers.add(asyncio.current_task())
        entered.set()
        await release.wait()
        return rows

    monkeypatch.setattr(supervisor.store, "unsettled", retain_original_read)
    supervisor.notify()
    stopping = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        stopping = create_owned_task(p.stop_supervisor())
        _, pending = await asyncio.wait({stopping}, timeout=.05)
        assert pending == {stopping}, (
            "Native question fixture cancelled its original observation before settlement"
        )
        assert readers and all(not reader.done() for reader in readers)
        release.set()
        outcome = await asyncio.wait_for(await_owned_task(stopping), 5)
        assert outcome.error is outcome.cancellation is None
        assert p.feature._question_supervisor_task.done()
    finally:
        release.set()
        if stopping is not None:
            await await_owned_task(stopping)


@pytest.mark.parametrize("carrier", ["cancellation", "mixed"])
async def test_native_question_fixture_retains_control_after_real_shutdown(
    native_question_peer, carrier,
):
    from kestrel_sovereign.execution_custody import (
        ExecutionCommitOutcomeError, execution_evidence_carriers,
    )

    p = native_question_peer
    withdrawal = asyncio.CancelledError("original fixture withdrawal")
    native = ExecutionCommitOutcomeError("unknown")
    original = (withdrawal if carrier == "cancellation" else
        BaseExceptionGroup("original native fixture control", [native, withdrawal]))
    await p.stop_supervisor()
    # Inject the original terminal carrier only after the actual feature has
    # physically retired. No cleanup failure is discarded or treated as ACK.
    with pytest.raises(BaseException) as caught:
        async with native_question_cleanup_errors():
            await p.feature.shutdown()
            raise original
    assert type(caught.value) is AssertionError, (
        "Native question control escaped pytest-safe fixture retirement"
    )
    assert caught.value.__cause__ is original
    assert any(error is withdrawal for error in execution_evidence_carriers(caught.value))
    if carrier == "mixed":
        assert any(error is native for error in execution_evidence_carriers(caught.value))


async def test_public_question_sender_retains_live_submission_ownership_until_receipt(
    native_question_peer,
):
    p = native_question_peer
    accepted, release = asyncio.Event(), asyncio.Event()

    class HoldNativeAcknowledgement:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            async def delayed(frame):
                if (
                    scope.get("method") == "POST"
                    and frame["type"] == "http.response.start"
                ):
                    accepted.set()
                    await release.wait()
                await send(frame)

            await self.app(scope, receive, delayed)

    p.app.add_middleware(HoldNativeAcknowledgement)
    sending = asyncio.create_task(
        p.feature.send_a2a_question("Peer", "Retain the physical original sender")
    )
    try:
        async with asyncio.timeout(5):
            await accepted.wait()
        [question] = await p.sender_manager.question_store.unsettled()
        assert p.sender_manager.outbound_store.submission_active(question.dispatch_id)
        dispatch = await p.sender_manager.outbound_store.get(question.dispatch_id)
        assert dispatch.state.value == "submitting" and not sending.done()
        release.set()
        result = await sending
        assert result.data["sent"] is True
        assert not p.sender_manager.outbound_store.submission_active(
            question.dispatch_id
        )
    finally:
        release.set()
        if not sending.done():
            sending.cancel()
        await asyncio.gather(sending, return_exceptions=True)


async def test_public_task_tool_continues_a_retained_native_task(local_native_peer):
    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router, feature._peer_requester = p.directory, p.requester
    feature._own_name = "Sender"
    original = await feature.send_a2a_task("Peer", "Start the native task")
    assert original.data["sent"] is True
    continued = await feature.send_a2a_task(
        "Peer",
        "Use this additional input",
        continue_dispatch_id=original.data["dispatch_id"],
    )
    assert continued.data["sent"] is True, continued
    assert continued.data["remote_task_id"] == original.data["remote_task_id"]
    assert continued.data["root_dispatch_id"] == original.data["dispatch_id"]
    assert continued.data["parent_dispatch_id"] == original.data["dispatch_id"]
    task = await p.manager.get_task_for_creator(
        original.data["remote_task_id"], PRINCIPAL, recipient_agent_id=p.recipient.did
    )
    assert len(task.history) == 2
    assert task.history[-1].parts[0].text == "Use this additional input"
    refused = await feature.send_a2a_task(
        "Peer",
        "Replace the context",
        context_id="another-context",
        continue_dispatch_id=continued.data["dispatch_id"],
    )
    assert refused.data["sent"] is False
    assert len(await p.sender_manager.outbound_store.list_recent()) == 2


async def test_refused_follow_up_releases_parent_without_replaying_attempt(
    local_native_peer, monkeypatch
):
    from kestrel_sovereign.features.peers.feature import PeersFeature

    p = local_native_peer
    feature = PeersFeature(p.sender)
    feature._peer_router, feature._peer_requester = p.directory, p.requester
    feature._own_name = "Sender"
    original = await feature.send_a2a_task("Peer", "Start the native task")
    store = p.sender_manager.outbound_store
    reserve = store.reserve

    async def revoke_after_reserve(*args, **kwargs):
        row = await reserve(*args, **kwargs)
        if kwargs.get("parent") is not None:
            p.route_state.allowed = False
        return row

    with monkeypatch.context() as patch:
        patch.setattr(store, "reserve", revoke_after_reserve)
        refused = await feature.send_a2a_task(
            "Peer", "Additional input", continue_dispatch_id=original.data["dispatch_id"]
        )
    assert refused.data["sent"] is False
    [child] = [row for row in await store.list_recent() if row.parent_dispatch_id]
    assert child.state.value == "not-sent"
    p.route_state.allowed = True
    retry = await feature.send_a2a_task(
        "Peer", "Additional input", continue_dispatch_id=original.data["dispatch_id"]
    )
    assert retry.data["sent"] is True
    assert retry.data["dispatch_id"] != child.dispatch_id
    task = await p.manager.get_task_for_creator(
        original.data["remote_task_id"], PRINCIPAL, recipient_agent_id=p.recipient.did
    )
    assert len(task.history) == 2
    assert await store.get(child.dispatch_id) == child


async def test_expired_question_follow_up_is_typed_and_does_not_reserve_child(
    native_question_peer,
):
    from datetime import datetime, timedelta

    from kestrel_sdk.tools.result import ToolResultStatus

    p = native_question_peer
    sent = await p.feature.send_a2a_question("Peer", "Keep the original deadline")
    assert sent.data["sent"] is True
    store = p.sender_manager.questions_for_actor(PRINCIPAL)
    question = await store.for_dispatch(sent.data["dispatch_id"])
    store._clock = lambda: datetime.fromisoformat(question.deadline) + timedelta(seconds=1)
    refused = await p.feature.send_a2a_task(
        "Peer", "Too late", continue_dispatch_id=sent.data["dispatch_id"]
    )
    assert refused.status is ToolResultStatus.ERROR and refused.data["sent"] is False
    assert "no longer live" in refused.error
    assert len(await p.sender_manager.outbound_store.list_recent()) == 1


async def test_native_follow_up_client_settles_its_original_question_on_read(
    native_question_peer,
):
    from kestrel_sovereign.features.tasks.feature import TaskFeature

    p = native_question_peer
    first = await p.feature.send_a2a_question("Peer", "Answer the original question")
    assert first.data["sent"] is True
    # Prove that the follow-up client's receipt owns this settlement. Resident
    # recovery must not hide a missing root-question acknowledgement.
    await p.stop_supervisor()
    followed = await p.feature.send_a2a_task(
        "Peer", "Additional context", continue_dispatch_id=first.data["dispatch_id"]
    )
    assert followed.data["sent"] is True
    inbox = TaskFeature(p.recipient)
    inbox.set_task_manager(p.manager)
    await inbox.respond_to_a2a_task(followed.data["remote_task_id"], "Final answer")
    questions = p.sender_manager.questions_for_actor(PRINCIPAL)
    assert (await questions.get(first.data["question_id"])).status == "WAITING"
    result = await p.feature.get_peer_task_result(followed.data["dispatch_id"])
    assert result.data["state"] == "completed"
    settled = await questions.get(first.data["question_id"])
    assert settled.status == "RESOLVED" and settled.receiver_settled
    root = await p.sender_manager.outbound_store.get(first.data["dispatch_id"])
    assert (await questions.retained_response(root)).status.message.parts[0].text == "Final answer"
    assert [wake.wave for wake in await questions.pending_wakes()] == ["answer"]


@pytest.mark.parametrize("expiration_phase", [None, "before-send", "http-dispatch"])
async def test_question_follow_up_deadline_is_rechecked_at_native_http(
    local_native_peer, expiration_phase
):
    from datetime import UTC, datetime, timedelta
    from uuid import uuid4

    from kestrel_sdk.native_a2a.types import Message, Part, Role, SendMessageRequest

    from kestrel_sovereign.a2a.extensions import question_correlation_metadata
    from kestrel_sovereign.a2a.stores.unified.question_store import QuestionConflict

    p = local_native_peer
    questions = p.sender_manager.questions_for_actor(PRINCIPAL)
    deadline = datetime.now(UTC) + timedelta(seconds=60)
    async with p.directory.open_a2a_session(p.requester, p.peer) as session:
        params = SendMessageRequest(
            tenant=p.scope.tenant,
            metadata=question_correlation_metadata("question", uuid4().hex),
            message=Message(
                message_id=uuid4().hex,
                role=Role.ROLE_USER,
                parts=[Part(text="Original question")],
            ),
            configuration={"return_immediately": True},
        )
        dispatch, wire = await session.reserve(
            params, dispatch_tool="send_a2a_question", verb="question"
        )
        await questions.reserve(
            dispatch,
            wire,
            origin_turn_id="turn",
            origin_session_id="chat",
            deadline=deadline,
        )
        first = await session.send(dispatch, wire)
        follow_up = SendMessageRequest(
            tenant=p.scope.tenant,
            message=Message(
                message_id=uuid4().hex,
                task_id=first.response.id,
                context_id=first.response.context_id,
                role=Role.ROLE_USER,
                parts=[Part(text="Question follow-up")],
            ),
            configuration={"return_immediately": True},
        )
        child, wire = await session.reserve(
            follow_up, dispatch_tool="send_a2a_task", verb="task", parent=first.dispatch
        )

        async def deadline_passes(_request):
            questions._clock = lambda: deadline + timedelta(seconds=1)

        if expiration_phase == "http-dispatch":
            session._http.event_hooks["request"].append(deadline_passes)
        elif expiration_phase == "before-send":
            await deadline_passes(None)
        if expiration_phase is None:
            await session.send(child, wire)
        else:
            with pytest.raises(QuestionConflict, match="no longer live"):
                await session.send(child, wire)
        retained = await p.sender_manager.outbound_store.get(child.dispatch_id)
        assert retained.state.value == (
            "acknowledged"
            if expiration_phase is None
            else "not-sent"
        ), "Question continuation crossed its permitted admission phase"
        task = await p.manager.get_task_for_creator(
            first.response.id, PRINCIPAL, recipient_agent_id=p.recipient.did
        )
        assert len(task.history) == (2 if expiration_phase is None else 1), (
            "Question continuation accepted the wrong input revision"
        )
        question = await questions.for_dispatch(first.dispatch.dispatch_id)
        assert question.deadline == deadline.isoformat(timespec="microseconds")


@pytest.mark.parametrize("fault", ["not-callable", "type", "scope", "routing-key"])
async def test_native_publication_requires_a_guard_for_its_exact_contract(publication, fault):
    from kestrel_sovereign.a2a.native_publication import NativeA2APublication

    p = publication
    if fault == "not-callable":
        with pytest.raises(TypeError, match="guard factory"):
            await NativeA2APublication.prepare(
                p.app.state.native_a2a_http, p.recipient, "registered-agent",
                p.publication.configuration, guard_factory=None,
            )
        assert p.app.routes == []
        return
    guard = (
        object() if fault == "type"
        else replace(p.guard, scope=NativeRecipientScope("did:foreign", p.guard.scope.tenant))
        if fault == "scope" else replace(p.guard, routing_key="another-agent")
    )
    p.publication._guard_factory = lambda: guard
    async with p.host.a2a_lifecycle_lease():
        with pytest.raises(TypeError if fault == "type" else ValueError):
            p.host._register_agent("registered-agent", p.recipient)
    assert p.app.routes == []
    assert p.host.get_agent("registered-agent") is None
