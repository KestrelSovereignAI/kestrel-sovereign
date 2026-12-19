"""Source-host gating for the bootstrap API-key endpoint (#1724).

``/api/auth/key`` hands out the live API key for first-run frontend setup. It
previously trusted the ENTIRE Docker bridge range ``172.16.0.0/12`` (~1M
addresses), so any co-resident container on a shared host could fetch sovereign
credentials. This narrows the trust to loopback + the Docker *gateway* only,
with an explicit operator allowlist for custom network topologies — not the
whole bridge subnet. A request that carries forwarding headers is refused
whatever its client host, since a proxy forwarded it for someone else (#3905).

The source host alone does not identify the page that asked. A browser sends
the request a site made from loopback when that site's name resolves to a
loopback address, so the request also has to name this host: its ``Host`` must
be one of the allowed hosts, and an ``Origin``, when the browser sends one,
must name one too.
"""
from __future__ import annotations

import ipaddress
import os
from collections.abc import Iterable
from urllib.parse import urlsplit

# Loopback plus the DEFAULT Docker bridge gateway (172.17.0.1). NOT the whole
# 172.16.0.0/12 range — a sibling container must not be trusted by default.
_DEFAULT_BOOTSTRAP_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "172.17.0.1"})

# Headers an intermediary adds when it forwards a request for another client.
# A browser or CLI on this host sends none of them, so their presence means
# the request did not originate here, whatever the server made of them (#3905).
_FORWARDING_HEADERS = frozenset({
    "forwarded",  # RFC 7239
    "via",  # RFC 9110 §7.6.3
    "x-real-ip",  # nginx
    "x-client-ip",
    "x-cluster-client-ip",
    "x-original-forwarded-for",
    "true-client-ip",  # Akamai, Cloudflare
    "cf-connecting-ip",  # Cloudflare, including cloudflared tunnels
    "fastly-client-ip",
})
_FORWARDING_HEADER_PREFIX = "x-forwarded-"  # -for, -host, -proto, -port, ...


def bootstrap_allowed_hosts() -> set[str]:
    """The exact set of source hosts allowed to fetch the bootstrap key.

    Operators on a non-default Docker network (custom gateway) add their gateway
    address via ``KESTREL_BOOTSTRAP_ALLOWED_HOSTS`` (comma-separated) rather than
    re-opening the whole bridge subnet.
    """
    extra = os.environ.get("KESTREL_BOOTSTRAP_ALLOWED_HOSTS", "")
    return set(_DEFAULT_BOOTSTRAP_HOSTS) | {
        h.strip() for h in extra.split(",") if h.strip()
    }


def is_bootstrap_host_allowed(client_host: str | None) -> bool:
    """Exact-match the request's client host against the allowed set.

    The client host is the server's, not necessarily the socket peer: uvicorn
    replaces a ``127.0.0.1`` peer with the client one ``X-Forwarded-For`` names.
    """
    if not client_host:
        return False
    return client_host in bootstrap_allowed_hosts()


def forwarding_header_names(header_names: Iterable[str]) -> list[str]:
    """The forwarding headers among ``header_names``, lowercased and sorted.

    The client host alone cannot carry this: uvicorn names the forwarded client
    only for one ``X-Forwarded-For`` line from ``127.0.0.1``. Two lines, an RFC
    7239 ``Forwarded`` header, or a proxy connecting from ``::1`` leave the
    loopback peer as the client, so a remote caller would pass the host check.
    """
    found = {
        name.lower()
        for name in header_names
        if name.lower() in _FORWARDING_HEADERS
        or name.lower().startswith(_FORWARDING_HEADER_PREFIX)
    }
    return sorted(found)


def _canonical_host(host: str) -> str:
    """``host`` lowercased, with an IP literal in its one canonical spelling.

    ``0:0:0:0:0:0:0:1`` and ``::1`` name the same address; a client that
    connects to a bind host spells it as configured (``cli_stop._origin``).
    """
    host = host.strip().lower()
    try:
        return ipaddress.ip_address(host).compressed
    except ValueError:
        return host


def _allowed_header_hosts() -> set[str]:
    """The allowed hosts as a ``Host`` or ``Origin`` may name them."""
    return {_canonical_host(host) for host in bootstrap_allowed_hosts()}


def _authority_host(authority: str) -> str | None:
    """The host an HTTP authority (``host[:port]``) names, canonicalized.

    ``None`` for anything that is not exactly a host with an optional numeric
    port: an empty value, an unbracketed IPv6 address, or trailing text.
    """
    authority = authority.strip().lower()
    if authority.startswith("["):
        end = authority.find("]")
        if end == -1:
            return None
        host, rest = authority[1:end], authority[end + 1:]
    else:
        host, colon, port = authority.partition(":")
        rest = colon + port
    if rest and not (rest.startswith(":") and rest[1:].isdigit()):
        return None
    return _canonical_host(host) if host else None


def is_bootstrap_authority_allowed(host_headers: Iterable[str]) -> bool:
    """Whether the request names exactly one allowed host in ``Host``.

    A site whose name resolves to a loopback address reaches this server from
    loopback, but its requests carry its own name as ``Host``. Only the
    allowed hosts (:func:`bootstrap_allowed_hosts`) name this host.
    """
    values = list(host_headers)
    if len(values) != 1:
        return False
    host = _authority_host(values[0])
    return host is not None and host in _allowed_header_hosts()


def is_bootstrap_origin_allowed(origins: Iterable[str]) -> bool:
    """Whether every ``Origin`` the request carries is an allowed host's origin.

    A request without ``Origin`` passes: browsers omit it on a same-origin
    ``GET``, which the ``Host`` check covers. ``null`` (a sandboxed or opaque
    origin), a scheme other than ``http``/``https``, and any origin with a
    path or query are refused. Credentials in the authority fail the host match.
    """
    for origin in origins:
        try:
            parts = urlsplit(origin.strip())
        except ValueError:  # e.g. an unclosed IPv6 bracket
            return False
        if (
            parts.scheme not in ("http", "https")
            or parts.path
            or parts.query
            or parts.fragment
        ):
            return False
        host = _authority_host(parts.netloc)
        if host is None or host not in _allowed_header_hosts():
            return False
    return True
