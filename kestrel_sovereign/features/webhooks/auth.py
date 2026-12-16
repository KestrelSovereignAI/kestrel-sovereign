"""
Authentication handlers for incoming webhooks.

Each handler validates a request against webhook-specific credentials.
All comparison operations use timing-safe algorithms to prevent
side-channel attacks.
"""

import hmac
import ipaddress
import logging
from typing import Any

from kestrel_sovereign.security.webhook_auth import HMACSignatureAuth, WebhookAuth

logger = logging.getLogger(__name__)


class NoAuth(WebhookAuth):
    """No authentication -- accepts every request.

    Suitable only for testing or trusted-network deployments.
    """

    def validate(
        self,
        *,
        headers: dict[str, str],
        body: bytes,
        source_ip: str,
    ) -> bool:
        return True


class BearerTokenAuth(WebhookAuth):
    """Validate a Bearer token in the Authorization header.

    Expected auth_config:
        {"token": "<shared-secret>"}
    """

    def __init__(self, auth_config: dict[str, Any]):
        self.expected_token: str = auth_config.get("token", "")
        if not self.expected_token:
            raise ValueError("BearerTokenAuth requires a non-empty 'token' in auth_config")

    def validate(
        self,
        *,
        headers: dict[str, str],
        body: bytes,
        source_ip: str,
    ) -> bool:
        auth_header = headers.get("authorization", "")
        if not auth_header.lower().startswith("bearer "):
            logger.debug("BearerTokenAuth: missing or malformed Authorization header")
            return False

        provided_token = auth_header[7:]  # strip "Bearer "
        return hmac.compare_digest(provided_token, self.expected_token)


class IPAllowlistAuth(WebhookAuth):
    """Validate that the source IP is in a configured allowlist.

    Supports individual IPs and CIDR ranges (e.g. ``192.168.1.0/24``).

    Expected auth_config:
        {"allowed_ips": ["192.168.1.0/24", "10.0.0.5"]}
    """

    def __init__(self, auth_config: dict[str, Any]):
        raw_ips = auth_config.get("allowed_ips", [])
        if not raw_ips:
            raise ValueError("IPAllowlistAuth requires a non-empty 'allowed_ips' list")

        self.networks = []
        for entry in raw_ips:
            try:
                self.networks.append(ipaddress.ip_network(entry, strict=False))
            except ValueError:
                logger.warning("IPAllowlistAuth: ignoring invalid network '%s'", entry)

        if not self.networks:
            raise ValueError("IPAllowlistAuth: no valid networks after parsing 'allowed_ips'")

    def validate(
        self,
        *,
        headers: dict[str, str],
        body: bytes,
        source_ip: str,
    ) -> bool:
        try:
            addr = ipaddress.ip_address(source_ip)
        except ValueError:
            logger.debug("IPAllowlistAuth: invalid source IP '%s'", source_ip)
            return False

        for network in self.networks:
            if addr in network:
                return True

        logger.debug("IPAllowlistAuth: source IP '%s' not in allowlist", source_ip)
        return False


def create_auth_handler(auth_type_value: str, auth_config: dict[str, Any]) -> WebhookAuth:
    """Factory function to create the correct auth handler from stored config.

    Args:
        auth_type_value: The string value of a WebhookAuthType enum member.
        auth_config: Auth-specific configuration dict.

    Returns:
        An instantiated WebhookAuth subclass.

    Raises:
        ValueError: If the auth_type is unknown.
    """
    from .models import WebhookAuthType

    try:
        auth_type = WebhookAuthType(auth_type_value)
    except ValueError:
        raise ValueError(f"Unknown webhook auth type: {auth_type_value}")

    if auth_type == WebhookAuthType.NONE:
        return NoAuth()
    elif auth_type == WebhookAuthType.BEARER_TOKEN:
        return BearerTokenAuth(auth_config)
    elif auth_type == WebhookAuthType.HMAC_SHA256:
        return HMACSignatureAuth(auth_config)
    elif auth_type == WebhookAuthType.IP_ALLOWLIST:
        return IPAllowlistAuth(auth_config)
    else:
        raise ValueError(f"Unsupported webhook auth type: {auth_type_value}")
