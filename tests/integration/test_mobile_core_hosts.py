"""Real two-host HTTPS preflight for #4639, not a positive mobile-auth proof."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import secrets
import socket
import ssl
import sys
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import (
    HTTPRedirectHandler,
    HTTPSHandler,
    ProxyHandler,
    Request,
    build_opener,
)

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from kestrel_sovereign.cli_demo import _build_smoke_env, _ephemeral_data_key

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
REPO = Path(__file__).resolve().parents[2]
LOOPBACK = "127.0.0.1"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _test_tls_files(path):
    """Issue a disposable private CA and a hostname-verified server cert."""
    path.mkdir(mode=0o700)
    now = datetime.now(UTC)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    host_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Core mobile host preflight CA")])
    host_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, LOOPBACK)])

    def certificate(subject, issuer, key):
        return (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer)
                .public_key(key.public_key()).serial_number(x509.random_serial_number())
                .not_valid_before(now - timedelta(minutes=1)).not_valid_after(now + timedelta(hours=1)))

    ca = (certificate(ca_name, ca_name, ca_key)
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
          .add_extension(x509.KeyUsage(digital_signature=False, content_commitment=False,
               key_encipherment=False, data_encipherment=False, key_agreement=False,
               key_cert_sign=True, crl_sign=True, encipher_only=False, decipher_only=False), critical=True)
          .sign(ca_key, hashes.SHA256()))
    host = (certificate(host_name, ca_name, host_key)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(LOOPBACK))]), critical=False)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(ca_key, hashes.SHA256()))
    ca_path, cert, key = (path / name for name in ("ca.pem", "host.pem", "host.key"))
    ca_path.write_bytes(ca.public_bytes(serialization.Encoding.PEM))
    cert.write_bytes(host.public_bytes(serialization.Encoding.PEM))
    with key.open("xb") as file:
        os.chmod(key, 0o600)
        file.write(host_key.private_bytes(serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return ssl.create_default_context(cafile=str(ca_path)), cert, key


@asynccontextmanager
async def fresh_host(home, cert, key, *, configure=None, occupied_socket=None, prior=None):
    if prior is not None and occupied_socket is None:
        raise ValueError("The restart must retain the original TLS origin")
    if prior is None:
        home.mkdir(mode=0o700)
    data = home / "agent_data" / "mobile-auth-preflight"
    manifest = home / "inception.json"
    env = (_build_smoke_env({"PATH": os.defpath, "HOME": str(home)}, home, data, _ephemeral_data_key())
           if prior is None else dict(prior))
    env.setdefault("KESTREL_API_KEY", secrets.token_urlsafe(32))  # fixture identity check only
    if prior is None:
        with (home / "setup.log").open("wb") as setup_log:
            setup = await asyncio.create_subprocess_exec(sys.executable, str(REPO / "scripts/setup_demo_agent.py"),
                "--data-dir", str(data), "--manifest", str(manifest), "--local-llm-only",
                cwd=home, env=env, stdin=asyncio.subprocess.DEVNULL, stdout=setup_log, stderr=setup_log)
            try:
                assert await asyncio.wait_for(setup.wait(), 45) == 0, "isolated Core inception failed"
            finally:
                if setup.returncode is None:
                    setup.kill()
                    await setup.wait()
    identity = json.loads(manifest.read_text())

    with (occupied_socket or socket.create_server((LOOPBACK, 0))) as listener, (home / "core.log").open("ab") as core_log:
        port = listener.getsockname()[1]
        origin = f"https://{LOOPBACK}:{port}"
        if configure is not None:
            await configure(env, identity, origin)
        # Pass the bound socket, avoiding a port race or any chance of probing
        # an unrelated localhost listener after choosing a port.
        listener.set_inheritable(True)
        core = await asyncio.create_subprocess_exec(sys.executable, "-m", "uvicorn", "kestrel_sovereign.server:app",
            "--fd", str(listener.fileno()), "--ssl-certfile", str(cert), "--ssl-keyfile", str(key),
            "--no-proxy-headers", "--timeout-graceful-shutdown", "5", "--workers", "1",
            cwd=home, env=env, stdin=asyncio.subprocess.DEVNULL, stdout=core_log, stderr=core_log,
            pass_fds=(listener.fileno(),))
        listener.close()
        try:
            yield origin, identity, core, env["KESTREL_API_KEY"], env
        finally:
            if core.returncode is None:
                core.terminate()
                try:
                    await asyncio.wait_for(core.wait(), 15)
                except TimeoutError:
                    core.kill()
                    await core.wait()
                    raise


async def get_response(client, origin, path, *, method="GET", headers=None):
    def request():
        target = Request(origin + path, headers=headers or {}, method=method)
        try:
            with client.open(target, timeout=3) as response:
                return response.status, response.read()
        except HTTPError as error:
            with error:
                return error.code, error.read()

    return await asyncio.to_thread(request)


async def wait_for_core(client, origin, child):
    async with asyncio.timeout(30):
        while True:
            assert child.returncode is None, "isolated Core exited before readiness"
            try:
                status, body = await get_response(client, origin, "/health")
            except (TimeoutError, URLError) as error:
                if isinstance(getattr(error, "reason", None), ssl.SSLCertVerificationError):
                    raise
            else:
                if status == 200 and json.loads(body).get("agent_initialized") is True:
                    return
            await asyncio.sleep(0.1)


@pytest.mark.skipif(os.name != "posix", reason="requires an isolated POSIX listener")
@pytest.mark.timeout(150)
async def test_two_real_core_hosts_keep_mobile_routes_closed_before_auth(tmp_path):
    trust, cert, key = _test_tls_files(tmp_path / "tls")
    client = build_opener(NoRedirect(), ProxyHandler({}), HTTPSHandler(context=trust))
    untrusted = build_opener(NoRedirect(), ProxyHandler({}), HTTPSHandler(context=ssl.create_default_context()))
    async with (fresh_host(tmp_path / "a", cert, key) as host_a,
                fresh_host(tmp_path / "b", cert, key) as host_b):
        assert host_a[0] != host_b[0] and host_a[2].pid != host_b[2].pid
        assert host_a[1]["agent_did"] != host_b[1]["agent_did"]
        assert host_a[1]["db_path"] != host_b[1]["db_path"]
        for origin, identity, child, readiness_key, _ in (host_a, host_b):
            await wait_for_core(client, origin, child)
            status, body = await get_response(client, origin, "/api/agents", headers={"X-API-Key": readiness_key})
            assert status == 200
            assert [(item["id"], item["is_demo"]) for item in json.loads(body)["agents"]] == [
                (identity["agent_did"], True),
            ]
            with pytest.raises(URLError) as refusal:
                await get_response(untrusted, origin, "/health")
            assert isinstance(refusal.value.reason, ssl.SSLCertVerificationError)
            assert (await get_response(client, origin, "/api/mobile"))[0] in (401, 403, 404)
            assert (await get_response(client, origin, "/mobile/oauth/authorize"))[0] in (401, 403, 404)
            assert (await get_response(client, origin, "/mobile/oauth/token", method="POST"))[0] in (401, 403, 404)
            # A readiness key establishes which fixture is running. It
            # neither installs nor makes a mobile route available.
            assert (await get_response(client, origin, "/api/mobile", headers={"X-API-Key": readiness_key}))[0] == 404
    for label, host in (("a", host_a), ("b", host_b)):
        assert host[2].returncode is not None
        assert host[3] not in (tmp_path / label / "core.log").read_text()
