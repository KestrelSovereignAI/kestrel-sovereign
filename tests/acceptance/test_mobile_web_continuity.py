"""Opt-in mobile acceptance outside the integration shard's 180s ceiling.

Run explicitly with an installed Chromium/Playwright and a local Ollama
model. The normal integration tier still runs browser issuer, SQL custody
and two-Core default-off HTTPS tests without those dependencies.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import shutil
import socket
from pathlib import Path
from urllib.parse import parse_qs, quote, urlencode, urlsplit
from uuid import UUID, uuid4

import httpx
import pytest
from authlib.oauth2.rfc7636.challenge import create_s256_code_challenge
from cryptography import x509
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from kestrel_sovereign.private_storage import (
    PrivateStorageError,
    exclusive_private_file_lock,
)
from kestrel_sovereign.security.opaque_credentials import new_opaque_credential
from tests.integration.test_mobile_browser import CLIENT_ID, local_issuer
from tests.integration.test_mobile_core_hosts import _test_tls_files, fresh_host

pytestmark = [pytest.mark.integration, pytest.mark.asyncio, pytest.mark.timeout(1500)]
OWNER = "synthetic-owner"
INVITEE = "synthetic-invitee"


async def ready(client, origin, process):
    async with asyncio.timeout(45):
        while process.returncode is None:
            try:
                response = await client.get(origin + "/health", timeout=3)
                if response.status_code == 200:
                    return
            except httpx.ConnectError:
                pass
            except httpx.ConnectTimeout:
                pass
            await asyncio.sleep(0.15)
    pytest.fail(f"Isolated Core did not become ready (exit={process.returncode})")


def certificate_pin(path):
    public = x509.load_pem_x509_certificate(path.read_bytes()).public_key()
    return base64.b64encode(hashlib.sha256(public.public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)).digest()).decode()


async def browser(config, module):
    node = shutil.which("node")
    assert node
    driver_path = Path(__file__).resolve().parents[1] / "integration" / "mobile_browser_client.cjs"
    driver = await asyncio.create_subprocess_exec(node, str(driver_path),
        env={"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "MOBILE_PROOF_PLAYWRIGHT": module},
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        body, error = await asyncio.wait_for(driver.communicate(json.dumps(config).encode()), 50)
        assert driver.returncode == 0, error.decode()
        return json.loads(body)
    finally:
        if driver.returncode is None:
            driver.kill()
            await driver.wait()


async def authorize(client, origin, *, account, module, pins, redirect):
    metadata = (await client.get(origin + "/mobile/oauth/metadata")).raise_for_status().json()
    state, verifier = new_opaque_credential(), new_opaque_credential()
    native = {"client_id": "kestrel-mobile", "redirect_uri": redirect, "resource": metadata["resource"],
        "response_type": "code", "scope": "sessions:read sessions:continue", "state": state,
        "code_challenge": create_s256_code_challenge(verifier), "code_challenge_method": "S256"}
    result = await browser({"mode": "device", "account": account, "pins": pins, "redirect": redirect, "origin": origin,
        "start": metadata["authorization_endpoint"] + "?" + urlencode(native)}, module)
    callback = urlsplit(result["callback"])
    assert callback._replace(query="").geturl() == redirect
    response = parse_qs(callback.query, strict_parsing=True)
    assert set(response) == {"code", "iss", "state"}
    assert response["state"] == [state] and response["iss"] == [metadata["issuer"]]
    exchange = {"grant_type": "authorization_code", "client_id": native["client_id"], "resource": native["resource"],
                "code": response["code"][0], "redirect_uri": redirect, "code_verifier": verifier}
    endpoint = metadata["token_endpoint"]
    assert (await client.post(endpoint, data=exchange | {"code_verifier": new_opaque_credential()})).status_code == 400
    pair = (await client.post(endpoint, data=exchange)).raise_for_status().json()
    assert (await client.post(endpoint, data=exchange)).status_code == 400
    return metadata, pair, (native["state"], verifier, response["code"][0])


def url_for(origin, identity, session):
    return f"{origin}/api/mobile/agents/{quote(identity['agent_did'], safe='')}/conversations/{session}"


def bearer(pair):
    return {"Authorization": "Bearer " + pair["access_token"]}


async def seed_web_chat(client, origin, session, web_headers):
    # A real signed browser account, not the fixture's operator key, sends
    # the original turn via the regular Console route.
    chat = origin + "/api/agent/invoke"
    web_prompt = "Remember the fictional bird color cobalt. Reply only: READY."
    web_turn = await client.post(chat, json={"input": web_prompt, "session_id": session}, headers=web_headers)
    assert web_turn.status_code == 200 and web_turn.json()["session_id"] == session
    return web_prompt


@pytest.mark.skipif(not os.environ.get("MOBILE_PROOF_PLAYWRIGHT"), reason="set MOBILE_PROOF_PLAYWRIGHT to a package.json beside Playwright")
@pytest.mark.parametrize("browser_only", [True, False], ids=["browser-and-scopes", "full-turn"])
async def test_both_hosts_resume_canonical_web_chat_and_cut_off_revoked_reply(tmp_path, browser_only):
    module = os.environ["MOBILE_PROOF_PLAYWRIGHT"]
    trust, cert, key = _test_tls_files(tmp_path / "core-tls")
    # Host listeners bind first, so OIDC can register those exact callbacks.
    listeners = [socket.create_server(("127.0.0.1", 0)) for _ in range(2)]
    origins = [f"https://127.0.0.1:{listener.getsockname()[1]}" for listener in listeners]
    async with local_issuer(tmp_path, origins=origins) as (idp, _issuer_trust, secret, _):
        redirect = idp + "/app-link"  # synthetic app-link fallback; shares the fixture listener
        idp_ca = tmp_path / "issuer-tls" / "ca.pem"
        pins = [certificate_pin(cert), certificate_pin(tmp_path / "issuer-tls" / "host.pem")]
        async with httpx.AsyncClient(verify=trust, trust_env=False, timeout=420, follow_redirects=False) as client:
            tickets = []
            for index, (origin, listener) in enumerate(zip(origins, listeners, strict=True)):
                home = tmp_path / f"core-{index}"
                installation, invited_session = uuid4(), uuid4()
                # Start without a device lane first. Only the isolated web
                # fixture operator may create the original canonical session.
                async def common(env, _identity, _origin):
                    env["KESTREL_ENV"] = "production"
                    env["KESTREL_ALLOWED_EMAILS"] = "same@example.invalid"
                    env["KESTREL_SESSION_SECRET"] = new_opaque_credential()
                    config = Path(_identity["data_dir"]) / "kestrel.toml"
                    from scripts.setup_demo_agent import build_demo_kestrel_toml
                    model = os.environ.get("MOBILE_PROOF_MODEL", "gemma4:31b")
                    if not model or not all(c.isalnum() or c in ":._-" for c in model):
                        raise ValueError("Use an installed local Ollama model")
                    config.write_text(build_demo_kestrel_toml(local_llm_only=True).replace(
                        'model           = "auto"\nselection_hints = ["llama3.2", "latest"]',
                        f'model           = "{model}"'))

                async with fresh_host(home, cert, key, configure=common, occupied_socket=listener) as initial:
                    await ready(client, origin, initial[2])
                    fixture_admin = {"X-API-Key": initial[3]}
                    new = await client.post(origin + "/api/conversations/new", headers=fixture_admin)
                    original = new.raise_for_status().json()["session_id"]
                    assert str(UUID(original)) == original

                async def configure(env, _identity, _origin, *, installation=installation, original=original,
                                    invited_session=invited_session, provisioned_owner=True):
                    if not provisioned_owner:
                        await common(env, _identity, _origin)
                    env["KESTREL_CORE_MOBILE"] = json.dumps({
                        "installation_id": str(installation), "origin": _origin, "client_id": "kestrel-mobile",
                        "redirect_uri": redirect, "provider_issuer": idp, "metadata_url": idp + "/.well-known/openid-configuration",
                        "provider_client": CLIENT_ID, "provider_secret": secret, "provider_ca": str(idp_ca),
                        "accounts": {OWNER: "owner", INVITEE: "invited"}, "sessions": [
                            *([{"id": original, "subject": OWNER, "read": True, "send": True}]
                              if provisioned_owner else []),
                            {"id": str(invited_session), "subject": INVITEE, "read": True, "send": False}]})

                def on_original_port(origin=origin):
                    return socket.create_server(("127.0.0.1", urlsplit(origin).port))

                async with fresh_host(home, cert, key, configure=configure, prior=initial[4],
                                      occupied_socket=on_original_port()) as host:
                    await ready(client, origin, host[2])
                    assert (await client.get(origin + "/api/auth/key")).status_code == 404
                    assert (await client.get(origin + "/", headers={"Accept": "text/html"})).headers["location"] == "/auth/login"
                    assert initial[2].pid != host[2].pid
                    canonical = Path(host[1]["db_path"]).resolve()
                    with (pytest.raises(PrivateStorageError, match="cannot lock"),
                          exclusive_private_file_lock(canonical.with_name(canonical.name + ".mobile-proof.lock"),
                                                       blocking=False)):
                        pytest.fail("The Core runtime did not retain its original writer lock")
                    web = await browser({"mode": "web", "account": "Owner", "pins": pins, "origin": origin,
                                         "start": origin + "/auth/login"}, module)
                    scoped = url_for(origin, host[1], original)
                    web_history = origin + "/api/conversations/" + original
                    web_headers = {"Cookie": web["cookie"]}
                    if not browser_only:
                        web_prompt = await seed_web_chat(client, origin, original, web_headers)
                    before = (await client.get(web_history, headers=web_headers)).raise_for_status().json()["messages"]
                    if not browser_only:
                        assert any(row["role"] == "user" and row["content"] == web_prompt for row in before)
                        assert any(row["role"] == "assistant" for row in before)
                        # The original web turn remains in Core's real
                        # discovery transcript. Only the trusted fixture
                        # operator completes onboarding before mobile sends.
                        setup = await client.post(origin + "/api/agent/invoke",
                            json={"input": "!skip-discovery", "session_id": original}, headers=fixture_admin)
                        assert setup.status_code == 200
                        before = (await client.get(web_history, headers=web_headers)).raise_for_status().json()["messages"]
                    metadata, pair, private = await authorize(client, origin, account="Owner", module=module,
                                                               pins=pins, redirect=redirect)
                    assert metadata["installation_id"] == str(installation)
                    assert (await client.get(web_history, headers=bearer(pair))).status_code == 401
                    assert (await client.get(scoped, headers=fixture_admin)).status_code == 401
                    assert (await client.get(scoped, headers=bearer(pair) | web_headers)).status_code == 401
                    assert (await client.get(url_for(origin, host[1], uuid4()), headers=bearer(pair))).status_code == 404
                    assert (await client.post(scoped + "/turn", headers=bearer(pair), json={"input": "!restart"})).status_code == 400
                    prompt = "What is the fictional bird's color? Reply with the color only."
                    if browser_only:
                        assert (await client.get(scoped, headers=bearer(pair))).status_code == 200
                        response = {"response": ""}
                    else:
                        response = (await client.post(scoped + "/turn", headers=bearer(pair),
                                                      json={"input": prompt})).raise_for_status().json()
                        assert response["session_id"] == original and "cobalt" in response["response"].casefold()
                        after = (await client.get(web_history, headers=web_headers)).raise_for_status().json()["messages"]
                        assert len(after) == len(before) + 2
                        assert any(row["id"] == response["id"] and row["content"] == response["response"] for row in after)

                    _, invited, other_private = await authorize(client, origin, account="Invitee", module=module,
                                                                 pins=pins, redirect=redirect)
                    assert (await client.get(scoped, headers=bearer(invited))).status_code == 404
                    invited_web = await browser({"mode": "web", "account": "Invitee", "pins": pins, "origin": origin,
                                                "start": origin + "/auth/login"}, module)
                    view = (await client.get(origin + "/api/mobile/web/conversations",
                        headers={"Cookie": invited_web["cookie"]})).raise_for_status().json()
                    assert [(p["session_id"], p["operation"]) for p in view["permissions"]] == [(str(invited_session), "read")]
                    assert (await client.get(web_history, headers={"Cookie": invited_web["cookie"]})).status_code == 403
                    invited_url = url_for(origin, host[1], invited_session)
                    app_visible = (await client.get(invited_url, headers=bearer(invited))).raise_for_status().json()
                    web_visible = (await client.get(invited_url.replace("/api/mobile/agents/", "/api/mobile/web/agents/"),
                        headers={"Cookie": invited_web["cookie"]})).raise_for_status().json()
                    assert app_visible == web_visible
                    assert (await client.post(url_for(origin, host[1], invited_session) + "/turn",
                        headers=bearer(invited), json={"input": "not admitted"})).status_code == 404

                    # Observe the committed opener before withdrawing, instead
                    # of timing revocation against client submission.
                    late_prompt = "Write a long story with 180 numbered paragraphs about a fictional train."
                    if not browser_only:
                        in_flight = asyncio.create_task(client.post(scoped + "/turn", headers=bearer(pair),
                                                                   json={"input": late_prompt}))
                        async with asyncio.timeout(25):
                            while True:
                                middle = (await client.get(web_history, headers=web_headers)).raise_for_status().json()["messages"]
                                if any(row["content"] == late_prompt for row in middle):
                                    break
                                assert not in_flight.done()
                                await asyncio.sleep(0.025)
                        assert not in_flight.done()
                    logout = await client.post(metadata["revocation_endpoint"], data={"token": pair["refresh_token"],
                        "client_id": "kestrel-mobile", "resource": metadata["resource"]})
                    assert logout.status_code == 200
                    retained = (await client.get(web_history, headers=web_headers)).raise_for_status().json()["messages"]
                    if not browser_only:
                        refused = await in_flight
                        assert refused.status_code in (403, 404) and "response" not in refused.json()
                        assert len(retained) == len(after) + 1 and retained[-1]["content"] == late_prompt
                    else:
                        assert retained == before
                    assert (await client.get(scoped, headers=bearer(pair))).status_code == 401
                    assert (await client.get(url_for(origin, host[1], invited_session), headers=bearer(invited))).status_code == 200
                    if tickets:
                        assert (await client.get(scoped, headers=bearer(tickets[0]))).status_code == 401
                    tickets.append(pair)

                async with fresh_host(home, cert, key, prior=host[4],
                                      occupied_socket=on_original_port()) as restarted:
                    await ready(client, origin, restarted[2])
                    assert (await client.get(scoped, headers=bearer(pair))).status_code == 401
                    cold = (await client.get(web_history, headers=web_headers)).raise_for_status().json()["messages"]
                    assert [(row["id"], row["role"]) for row in cold] == [(row["id"], row["role"]) for row in retained]
                    assert (await client.get(origin + "/mobile/oauth/metadata")).json()["installation_id"] == str(installation)
                    # A lost pathname is a latched refusal; returning the
                    # old name mid-process must not silently reopen the lane.
                    lock_path = canonical.with_name(canonical.name + ".mobile-proof.lock")
                    moved = lock_path.with_suffix(".moved")
                    lock_path.rename(moved)
                    try:
                        assert (await client.get(origin + "/mobile/oauth/metadata")).status_code == 503
                    finally:
                        moved.rename(lock_path)
                    assert (await client.get(origin + "/mobile/oauth/metadata")).status_code == 503

                if browser_only:
                    if index == 0:
                        previous_id = installation
                        installation = uuid4()
                        async def reprovision(env, identity, reprovisioned_origin):
                            await configure(env, identity, reprovisioned_origin,
                                installation=installation, provisioned_owner=False)
                        async with fresh_host(tmp_path / "replacement", cert, key, configure=reprovision,
                                              occupied_socket=on_original_port()) as new_host:
                            await ready(client, origin, new_host[2])
                            moved_metadata = (await client.get(origin + "/mobile/oauth/metadata")).raise_for_status().json()
                            assert moved_metadata["installation_id"] == str(installation) != str(previous_id)
                            moved_url = url_for(origin, new_host[1], invited_session)
                            assert (await client.get(moved_url, headers=bearer(invited))).status_code == 401
                            _, new_grant, _ = await authorize(client, origin, account="Invitee", module=module,
                                                              pins=pins, redirect=redirect)
                            assert (await client.get(moved_url, headers=bearer(new_grant))).status_code == 200
                log = (home / "core.log").read_text()
                for sensitive in (*private, *other_private, pair["access_token"], pair["refresh_token"],
                                  web["cookie"], prompt, late_prompt, response["response"].strip()):
                    assert not sensitive or sensitive not in log
