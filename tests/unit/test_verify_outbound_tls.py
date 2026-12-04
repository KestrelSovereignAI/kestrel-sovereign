import json
import sys
from http.server import BaseHTTPRequestHandler

import pytest

from scripts import verify_outbound_tls
from scripts.verify_outbound_tls import HELLO_RETRY_RANDOM, HandshakeRecords, Negotiation, main
from tests.utils.tls import make_tls_contexts, tls_http_server


def server_hello(group, random_bytes=b"\0" * 32):
    key_share = group.to_bytes(2, "big") + b"\0\x01\1"
    extensions = b"\0\x2b\0\x02\x03\x04\0\x33\0\x05" + key_share
    return b"\x03\x03" + random_bytes + b"\0\x13\x01\0" + len(extensions).to_bytes(2, "big") + extensions


def handshake_record(body):
    message = b"\x02" + len(body).to_bytes(3, "big") + body
    return b"\x16\x03\x03" + len(message).to_bytes(2, "big") + message


@pytest.mark.parametrize(("code", "group", "status"), [
    (0x11EC, "X25519MLKEM768", "hybrid"),
    (0x001D, "X25519", "classical"),
    (0x6399, "X25519Kyber768Draft00", "unverified"),
])
def test_fragmented_grpc_tls_records_report_the_selected_group(code, group, status):
    observed = Negotiation()
    parser = HandshakeRecords(observed)
    record = handshake_record(server_hello(code))
    parser.receive(record[:3])
    parser.receive(record[3:31])
    assert observed.result(True)["status"] == "unverified"

    parser.receive(record[31:])
    assert observed.result(True) == {
        "status": status, "tls": "TLS 1.3", "group": group, "server_signature": None,
        "verified": True,
    }
    assert observed.result(False)["status"] == "unverified"


def test_hello_retry_and_authentication_do_not_replace_the_negotiated_group():
    observed = Negotiation()
    observed.observe(2, server_hello(0x11EC, HELLO_RETRY_RANDOM))
    assert observed.result(True)["group"] is None

    observed.observe(2, server_hello(0x001D))
    observed.observe(15, b"\x08\x04\0\0")
    assert observed.result(True) == {
        "status": "classical", "tls": "TLS 1.3", "group": "X25519",
        "server_signature": "rsa_pss_rsae_sha256", "verified": True,
    }


def test_grpc_parser_stops_before_encrypted_tls12_handshake_messages():
    observed = Negotiation()
    parser = HandshakeRecords(observed)
    tls12_hello = b"\x03\x03" + b"\0" * 32 + b"\0\0\x9c\0"
    parser.receive(handshake_record(tls12_hello))
    parser.receive(b"\x14\x03\x03\0\x01\x01")
    parser.receive(handshake_record(server_hello(0x11EC)))
    assert observed.result(True)["tls"] == "TLS 1.2"
    assert observed.result(True)["group"] is None


def test_observed_group_does_not_count_when_the_peer_certificate_is_rejected(tmp_path, monkeypatch, capsys):
    tls, _, _ = make_tls_contexts(tmp_path)
    # The server uses an untrusted certificate and never receives an HTTP request.
    with tls_http_server(tls, BaseHTTPRequestHandler) as server:
        monkeypatch.setattr(sys, "argv", ["verify_outbound_tls", "--requests", f"localhost:{server.server_port}"])
        main()

    _, row = map(json.loads, capsys.readouterr().out.splitlines())
    assert row["tls"] == "TLS 1.3"
    assert row["group"]
    assert row["status"] == "unverified"
    assert row["verified"] is False
    assert row["error"] == "SSLError"


def test_credential_bearing_targets_are_never_probed_or_printed(monkeypatch, capsys):
    targets = ["--httpx", "--httpx2", "--requests", "--grpc"]
    supplied = "synthetic-user:synthetic-token@example.test"
    monkeypatch.setattr(sys, "argv", ["verify_outbound_tls", *(value for flag in targets for value in (flag, supplied))])
    calls = []
    monkeypatch.setattr(verify_outbound_tls, "measure_https", lambda *args: calls.append(args))
    monkeypatch.setattr(verify_outbound_tls, "measure_grpc", lambda *args: calls.append(args))

    main()

    written = capsys.readouterr().out
    assert calls == []
    assert "synthetic-user" not in written and "synthetic-token" not in written
    _, *rows = map(json.loads, written.splitlines())
    assert len(rows) == len(targets)
    assert all(row["host"] is None and row["error"] == "InvalidEndpoint" for row in rows)
