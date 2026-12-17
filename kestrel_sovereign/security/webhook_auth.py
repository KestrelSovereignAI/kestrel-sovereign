"""Webhook authentication shared by minimal callback hosts and agent features."""

import hashlib
import hmac
import logging
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


class WebhookAuth(ABC):
    """Base class for webhook authentication strategies."""

    @abstractmethod
    def validate(
        self,
        *,
        headers: dict[str, str],
        body: bytes,
        source_ip: str,
    ) -> bool:
        """Return True if the request is authenticated.

        Args:
            headers: HTTP request headers (lower-cased keys).
            body: Raw request body bytes.
            source_ip: Client IP address string.
        """
        ...


class HMACSignatureAuth(WebhookAuth):
    """Validate an HMAC-SHA256 signature of the request body.

    This is the pattern used by GitHub, Stripe, and many other webhook
    providers. The sender computes ``HMAC-SHA256(secret, body)`` and
    sends the hex digest in a configurable header.

    Expected auth_config:
        {
            "secret": "<shared-hmac-secret>",
            "header": "X-Hub-Signature-256"   # optional, defaults to X-Hub-Signature-256
            "prefix": "sha256="               # optional, defaults to "sha256="
        }
    """

    def __init__(self, auth_config: dict[str, Any]):
        self.secret: str = auth_config.get("secret", "")
        if not self.secret:
            raise ValueError("HMACSignatureAuth requires a non-empty 'secret' in auth_config")
        self.header_name: str = auth_config.get("header", "x-hub-signature-256").lower()
        self.prefix: str = auth_config.get("prefix", "sha256=")

    def validate(
        self,
        *,
        headers: dict[str, str],
        body: bytes,
        source_ip: str,
    ) -> bool:
        signature_header = headers.get(self.header_name, "")
        if not signature_header:
            logger.debug("HMACSignatureAuth: missing signature header '%s'", self.header_name)
            return False

        # Strip the prefix (e.g. "sha256=")
        if self.prefix and signature_header.startswith(self.prefix):
            provided_hex = signature_header[len(self.prefix) :]
        else:
            provided_hex = signature_header

        expected_hex = hmac.new(
            self.secret.encode("utf-8"),
            body,
            hashlib.sha256,
        ).hexdigest()

        return hmac.compare_digest(provided_hex, expected_hex)
