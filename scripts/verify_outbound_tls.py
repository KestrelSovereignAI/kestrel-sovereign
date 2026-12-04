#!/usr/bin/env python3
"""Record TLS negotiation from installed HTTP and gRPC clients without credentials."""

import argparse
import asyncio
import importlib
import json
import select
import socket
import ssl
import sys
import time
from concurrent.futures import Future
from importlib import metadata
from threading import Thread
from typing import Callable
from unittest.mock import patch
from urllib.parse import SplitResult, urlsplit


GROUPS = {
    0x0017: "secp256r1",
    0x0018: "secp384r1",
    0x0019: "secp521r1",
    0x001D: "X25519",
    0x001E: "X448",
    0x11EB: "SecP256r1MLKEM768",
    0x11EC: "X25519MLKEM768",
    0x11ED: "SecP384r1MLKEM1024",
    0x6399: "X25519Kyber768Draft00",
}
SIGNATURES = {
    0x0403: "ecdsa_secp256r1_sha256",
    0x0503: "ecdsa_secp384r1_sha384",
    0x0603: "ecdsa_secp521r1_sha512",
    0x0804: "rsa_pss_rsae_sha256",
    0x0805: "rsa_pss_rsae_sha384",
    0x0806: "rsa_pss_rsae_sha512",
    0x0807: "ed25519",
    0x0808: "ed448",
    0x0809: "rsa_pss_pss_sha256",
    0x080A: "rsa_pss_pss_sha384",
    0x080B: "rsa_pss_pss_sha512",
}
HELLO_RETRY_RANDOM = bytes.fromhex(
    "cf21ad74e59a6111be1d8c021e65b891c2a211167abb8c5e079e09e2c8a8339c"
)
HYBRID_GROUPS = {0x11EB, 0x11EC, 0x11ED}
CLASSICAL_GROUPS = {0x0017, 0x0018, 0x0019, 0x001D, 0x001E}
VERSIONS = {0x0303: "TLS 1.2", 0x0304: "TLS 1.3"}
TIMEOUT = 7


def uint(data: bytes) -> int:
    return int.from_bytes(data, "big")


class Negotiation:
    def __init__(self) -> None:
        self.version: int | None = None
        self.group: int | None = None
        self.signature: int | None = None

    def observe(self, kind: int, body: bytes) -> None:
        if kind == 2:
            self._server_hello(body)
        if kind == 12 and self.version == 0x0303 and len(body) >= 4 and body[0] == 3:
            self.group = uint(body[1:3])
            signature_offset = 4 + body[3]
            if signature_offset + 2 <= len(body):
                self.signature = uint(body[signature_offset:signature_offset + 2])
        if kind == 15 and self.version == 0x0304 and len(body) >= 2:
            self.signature = uint(body[:2])

    def _server_hello(self, body: bytes) -> None:
        if len(body) < 38 or body[2:34] == HELLO_RETRY_RANDOM:
            return
        extension_header = 38 + body[34]
        if extension_header > len(body):
            return
        if len(body) == extension_header:
            self.version = uint(body[:2])
            return
        offset = extension_header + 2
        if len(body) < offset or offset + uint(body[extension_header:offset]) != len(body):
            return
        self.version = uint(body[:2])
        while offset + 4 <= len(body):
            extension_type = uint(body[offset:offset + 2])
            end = offset + 4 + uint(body[offset + 2:offset + 4])
            payload = body[offset + 4:end]
            if end > len(body):
                return
            if extension_type == 43 and len(payload) == 2:
                self.version = uint(payload)
            if extension_type == 51 and len(payload) >= 5:
                self.group = uint(payload[:2])
            offset = end

    def result(self, verified: bool) -> dict:
        status = "unverified"
        if verified and self.group in HYBRID_GROUPS:
            status = "hybrid"
        if verified and self.group in CLASSICAL_GROUPS:
            status = "classical"
        return {
            "status": status,
            "verified": verified,
            "tls": VERSIONS.get(self.version),
            "group": code_name(self.group, GROUPS),
            "server_signature": code_name(self.signature, SIGNATURES),
        }


def code_name(value: int | None, names: dict[int, str]) -> str | None:
    return None if value is None else names.get(value, f"0x{value:04x}")


class ProbeError(Exception):
    """An expected probe failure whose public detail is its exception type."""


def parse_endpoint(host: str) -> SplitResult:
    """Accept only host[:port], including bracketed IPv6 literals."""
    if not host or any(char in "@/\\?#" or char.isspace() or not char.isprintable() for char in host):
        raise ProbeError("InvalidEndpoint")
    try:
        endpoint = urlsplit(f"//{host}")
        if not endpoint.hostname or endpoint.port == 0:
            raise ValueError
    except ValueError:
        raise ProbeError("InvalidEndpoint") from None
    return endpoint


def measure_https(driver: str, host: str, observed: Negotiation) -> None:
    def capture(_connection, direction, _version, record_type, kind, data):
        if direction == "read" and record_type == 22:
            observed.observe(kind, data[4:])

    def instrument(wrap: Callable) -> Callable:
        def wrap_and_capture(context, *args, **kwargs):
            context._msg_callback = capture
            return wrap(context, *args, **kwargs)

        return wrap_and_capture

    url = f"https://{host}/"
    # Use the libraries' public trust defaults, bypassing local CA overrides,
    # proxies, and netrc. HEAD never sends customer data.
    with (
        patch.object(ssl.SSLContext, "wrap_socket", instrument(ssl.SSLContext.wrap_socket)),
        patch.object(ssl.SSLContext, "wrap_bio", instrument(ssl.SSLContext.wrap_bio)),
    ):
        if driver in {"httpx", "httpx2"}:
            library = importlib.import_module(driver)

            async def head():
                async with library.AsyncClient(trust_env=False, timeout=TIMEOUT) as client:
                    await client.head(url)

            try:
                asyncio.run(head())
            except (library.HTTPError, library.InvalidURL) as exc:
                raise ProbeError(type(exc).__name__) from exc
        else:
            import requests

            try:
                with requests.Session() as session:
                    session.trust_env = False
                    session.head(url, timeout=TIMEOUT, allow_redirects=False)
            except requests.RequestException as exc:
                raise ProbeError(type(exc).__name__) from exc


class HandshakeRecords:
    """Read public handshake messages from the gRPC transport's server stream."""

    def __init__(self, observed: Negotiation) -> None:
        self.observed = observed
        self.records = bytearray()
        self.messages = bytearray()
        self.finished = False

    def receive(self, chunk: bytes) -> None:
        if self.finished or self.observed.group is not None:
            return
        self.records.extend(chunk)
        while len(self.records) >= 5:
            kind = self.records[0]
            end = 5 + uint(self.records[3:5])
            if len(self.records) < end:
                return
            if kind == 20 and self.observed.version == 0x0303:
                self.finished = True
                self.records.clear()
                self.messages.clear()
                return
            if kind == 22:
                self.messages.extend(self.records[5:end])
                self._observe_messages()
            del self.records[:end]

    def _observe_messages(self) -> None:
        while len(self.messages) >= 4:
            end = 4 + uint(self.messages[1:4])
            if len(self.messages) < end:
                return
            self.observed.observe(self.messages[0], bytes(self.messages[4:end]))
            del self.messages[:end]


def forward_tls(listener: socket.socket, host: str, port: int, observed: Negotiation) -> None:
    deadline = time.monotonic() + TIMEOUT
    incoming, _ = listener.accept()
    with incoming, socket.create_connection((host, port), timeout=TIMEOUT) as upstream:
        parser = HandshakeRecords(observed)
        while (remaining := deadline - time.monotonic()) > 0:
            ready = select.select([incoming, upstream], [], [], remaining)[0]
            for connection in ready:
                connection.settimeout(max(0.001, deadline - time.monotonic()))
                chunk = connection.recv(65536)
                if not chunk:
                    return
                if connection is upstream:
                    parser.receive(chunk)
                output = incoming if connection is upstream else upstream
                output.settimeout(max(0.001, deadline - time.monotonic()))
                output.sendall(chunk)


def measure_grpc(peer: SplitResult, observed: Negotiation) -> None:
    import grpc

    # The relay observes only the public TLS handshake and leaves the gRPC
    # client's TLS stack, SNI, HTTP/2, and certificate validation in place.
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(TIMEOUT)
        endpoint = f"127.0.0.1:{listener.getsockname()[1]}"
        options = (("grpc.ssl_target_name_override", peer.hostname), ("grpc.enable_http_proxy", 0))
        relay: Future[None] = Future()

        def run_relay() -> None:
            try:
                forward_tls(listener, peer.hostname, peer.port or 443, observed)
            except OSError as exc:
                relay.set_exception(exc)
            else:
                relay.set_result(None)

        # A platform DNS lookup can outlast the probe deadline. The caller
        # waits only for gRPC readiness and never blocks on relay teardown.
        Thread(target=run_relay, daemon=True).start()
        with grpc.secure_channel(endpoint, grpc.ssl_channel_credentials(), options=options) as channel:
            try:
                grpc.channel_ready_future(channel).result(timeout=TIMEOUT + 1)
            except grpc.FutureTimeoutError as exc:
                if relay.done() and relay.exception() is not None:
                    relay.result()
                raise ProbeError(type(exc).__name__) from exc


def package_version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--httpx", action="append", default=[], metavar="HOST")
    parser.add_argument("--httpx2", action="append", default=[], metavar="HOST")
    parser.add_argument("--requests", action="append", default=[], metavar="HOST")
    parser.add_argument("--grpc", action="append", default=[], metavar="HOST")
    args = parser.parse_args()
    print(json.dumps({"environment": {
        "python": sys.version.split()[0],
        "openssl": ssl.OPENSSL_VERSION,
        "packages": {name: package_version(name) for name in (
            "kestrel-sovereign", "frinz", "httpx", "httpx2", "httpcore", "requests", "urllib3",
            "grpcio", "google-auth", "openai", "anthropic", "google-cloud-storage",
        )},
    }}), flush=True)
    for driver, targets in vars(args).items():
        for target in targets:
            observed = Negotiation()
            host = None
            error = None
            try:
                peer = parse_endpoint(target)
                host = peer.netloc
                if driver == "grpc":
                    measure_grpc(peer, observed)
                else:
                    measure_https(driver, host, observed)
            except ProbeError as exc:
                error = str(exc)
            except (ImportError, OSError) as exc:
                # Exception messages can contain request details.
                error = type(exc).__name__
            print(json.dumps({"transport": driver, "host": host,
                              **observed.result(error is None), "error": error}), flush=True)


if __name__ == "__main__":
    main()
