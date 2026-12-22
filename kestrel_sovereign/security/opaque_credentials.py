"""Shared custody primitives for randomly generated authorization handles."""

import hashlib
import re
import secrets


def new_opaque_credential() -> str:
    """Return an opaque 256-bit handle; persist only its digest."""
    return secrets.token_urlsafe(32)


def opaque_credential_digest(credential: str) -> str:
    if not isinstance(credential, str) or re.fullmatch(r"[A-Za-z0-9_-]{43}", credential) is None:
        raise ValueError("Invalid opaque authorization secret")
    return hashlib.sha256(credential.encode("ascii")).hexdigest()
