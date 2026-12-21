"""The host's Sovereign identity record (#4585, #4586).

A channel adapter can prove who sent a message: the SDK's
:class:`~kestrel_sdk.channels.VerifiedSender` carries what its transport
proved. It never decides who that sender *is*. This record does. Per
Sovereign, it lists the channel identities that are the Sovereign, and those
that belong to other known principals (an operator's Claude Code or Codex
session, for example).

The record is host configuration, under architect ruling rv-4585-1:

* **No turn can write it.** It is one file outside every agent's data
  directory and computer-use allow-list: the path in
  ``KESTREL_SENDER_IDENTITIES_PATH``, else
  ``<host data>/sender-identities.json``. No API, chat, channel or tool path
  writes it, and configuration validation refuses a path inside either
  (:func:`refuse_agent_owned_record_path`).
* **Keyed per Sovereign.** Each section names the pinned Sovereign identity
  document it belongs to: the document's DID and the SHA-256 fingerprint of
  the whole document. An agent consults only the section bound to its own
  pinned trust root, so one host can hold agents of more than one Sovereign.
* **Not signed now.** The format names the bytes a signature would cover
  (:func:`canonical_sender_identities_bytes`) and reserves ``signature`` and
  ``signatures``. A record that carries either is refused until a reader can
  verify one, rather than read as if it were verified.
* **Tamper-evident.** Its digest, the SHA-256 of those canonical bytes, is
  logged at boot and on every change. A change is shown to the Sovereign on
  their next API-key turn, and the changed record verifies nobody until then
  (:mod:`kestrel_sovereign.verified_senders.resolution`).
* **Fails closed.** A missing, unreadable or malformed record verifies nobody.
  An identity listed under two principals of one Sovereign verifies neither.

Identities match exactly, as the SDK requires: nothing is normalized, and how
an identity renders is never evidence of who it is.

The format::

    {
      "artifact_type": "kestrel.sender_identities.v1",
      "version": 1,
      "sovereigns": [
        {
          "did": "did:web:example.com:sovereign",
          "document_sha256": "<64 lowercase hex: the pinned document's fingerprint>",
          "identities": [{"scheme": "telegram", "identity": "123456789"}],
          "principals": [
            {"name": "claude-code",
             "identities": [{"scheme": "email", "identity": "agent@example.com"}]}
          ]
        }
      ]
    }

``document_sha256`` is
:func:`~kestrel_sovereign.constitution.grants.sovereign_document_fingerprint`
of the document ``KESTREL_SOVEREIGN_TRUST_ROOT_PATH`` pins.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Optional

from kestrel_sovereign._regular_file import NotARegularFileError, read_regular_file
from kestrel_sovereign.paths import host_data_dir
from kestrel_sovereign.security.path_identity import paths_overlap_by_filesystem_identity

SENDER_IDENTITIES_TYPE = "kestrel.sender_identities.v1"
SENDER_IDENTITIES_VERSION = 1
SENDER_IDENTITIES_PATH_ENV = "KESTREL_SENDER_IDENTITIES_PATH"
DEFAULT_SENDER_IDENTITIES_FILENAME = "sender-identities.json"
MAX_SENDER_IDENTITIES_BYTES = 256 * 1024

#: The principal name the Sovereign's own identities resolve to.
SOVEREIGN_PRINCIPAL = "sovereign"
API_KEY_SCHEME = "api_key"

#: Every field a future signature covers, so the canonical bytes and the
#: unknown-field refusal cannot disagree.
_SIGNED_FIELDS = ("artifact_type", "version", "sovereigns")
_SIGNATURE_FIELDS = ("signature", "signatures")
_SECTION_FIELDS = frozenset({"did", "document_sha256", "identities", "principals"})
_REQUIRED_SECTION_FIELDS = frozenset({"did", "document_sha256", "identities"})
_PRINCIPAL_FIELDS = frozenset({"name", "identities"})
_IDENTITY_FIELDS = frozenset({"scheme", "identity"})

# The SDK's VerifiedSender bounds: a record identity the SDK could never carry
# would silently match nothing, so the record refuses it instead.
_SCHEME = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_MAX_IDENTITY_LENGTH = 512
_PRINCIPAL_NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}")
_DID = re.compile(r"did:[a-z0-9]+:[\x21-\x7e]{1,2048}")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class SenderIdentityRecordError(ValueError):
    """The configured Sovereign identity record verifies nobody.

    Messages name the record's path and the field at fault, never an identity
    the record lists.
    """


class SenderIdentityRecordMissing(SenderIdentityRecordError):
    """No record exists at the configured path."""


class SenderIdentityRecordPathError(SenderIdentityRecordError):
    """The record's configured path is inside something an agent can write."""


@dataclass(frozen=True, slots=True)
class SenderIdentity:
    """One channel identity, matched exactly against a ``VerifiedSender``."""

    scheme: str
    identity: str


@dataclass(frozen=True)
class SovereignSection:
    """The identities one pinned Sovereign identity document governs.

    ``principals`` maps every unambiguous identity to its principal name
    (:data:`SOVEREIGN_PRINCIPAL` for the Sovereign). ``ambiguous`` holds the
    identities listed under more than one principal, which resolve to nobody.
    """

    did: str
    document_sha256: str
    principals: Mapping[SenderIdentity, str]
    ambiguous: frozenset[SenderIdentity]

    def principal_for(self, identity: SenderIdentity) -> str | None:
        """The principal ``identity`` is, or ``None`` when unlisted or ambiguous."""

        if identity in self.ambiguous:
            return None
        return self.principals.get(identity)


@dataclass(frozen=True)
class SenderIdentityRecord:
    """A well-formed record, read from one file."""

    path: str
    sha256: str
    sections: Mapping[str, SovereignSection]
    conflicted_api_keys: frozenset[SenderIdentity]

    def section_for(self, *, did: str, document_sha256: str) -> SovereignSection | None:
        """The section bound to exactly this pinned document, or ``None``."""

        section = self.sections.get(did)
        if section is None or section.document_sha256 != document_sha256:
            return None
        return section

    def delegates_api_key(self, identity: SenderIdentity) -> bool:
        return identity in self.conflicted_api_keys or any(
            section.principal_for(identity) not in (None, SOVEREIGN_PRINCIPAL)
            for section in self.sections.values()
        )


def _refuse(path: object, message: str) -> SenderIdentityRecordError:
    return SenderIdentityRecordError(f"sender identity record {path} refused: {message}")


def canonical_sender_identities_bytes(record: Mapping[str, Any]) -> bytes:
    """The bytes the record's digest, and any future signature, cover."""

    return json.dumps(
        {name: record.get(name) for name in _SIGNED_FIELDS},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _exact_fields(
    path: object,
    value: object,
    *,
    where: str,
    allowed: frozenset[str],
    required: frozenset[str],
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _refuse(path, f"{where} must be an object")
    keys = set(value)
    if not keys <= allowed:
        raise _refuse(path, f"{where} has unknown fields")
    if not required <= keys:
        raise _refuse(path, f"{where} is missing {sorted(required - keys)}")
    return value


def _identities(path: object, value: object, *, where: str) -> tuple[SenderIdentity, ...]:
    if not isinstance(value, list):
        raise _refuse(path, f"{where} identities must be a list")
    parsed: list[SenderIdentity] = []
    for index, entry in enumerate(value):
        item_where = f"{where} identity {index}"
        fields = _exact_fields(
            path, entry, where=item_where, allowed=_IDENTITY_FIELDS, required=_IDENTITY_FIELDS
        )
        scheme = fields["scheme"]
        if type(scheme) is not str or not _SCHEME.fullmatch(scheme):
            raise _refuse(
                path,
                f"{item_where} scheme must be a lowercase token of at most 32 "
                "characters matching [a-z][a-z0-9_-]*",
            )
        identity = fields["identity"]
        if (
            type(identity) is not str
            or not identity
            or len(identity) > _MAX_IDENTITY_LENGTH
            or identity != identity.strip()
            or not identity.isprintable()
        ):
            raise _refuse(
                path,
                f"{item_where} identity must be a non-empty printable string of at "
                f"most {_MAX_IDENTITY_LENGTH} characters without surrounding whitespace",
            )
        if scheme == API_KEY_SCHEME and not _SHA256_HEX.fullmatch(identity):
            raise _refuse(path, f"{item_where} API key identity must be a SHA-256 fingerprint")
        parsed.append(SenderIdentity(scheme=scheme, identity=identity))
    if len(set(parsed)) != len(parsed):
        raise _refuse(path, f"{where} lists one identity twice")
    return tuple(parsed)


def _section(path: object, value: object, *, index: int) -> SovereignSection:
    where = f"sovereign {index}"
    fields = _exact_fields(
        path, value, where=where, allowed=_SECTION_FIELDS, required=_REQUIRED_SECTION_FIELDS
    )
    did = fields["did"]
    if type(did) is not str or not _DID.fullmatch(did):
        raise _refuse(path, f"{where} did must be a DID")
    document_sha256 = fields["document_sha256"]
    if type(document_sha256) is not str or not _SHA256_HEX.fullmatch(document_sha256):
        raise _refuse(
            path, f"{where} document_sha256 must be 64 lowercase hex characters"
        )
    listed: list[tuple[str, tuple[SenderIdentity, ...]]] = [
        (SOVEREIGN_PRINCIPAL, _identities(path, fields["identities"], where=where))
    ]
    principals = fields.get("principals", [])
    if not isinstance(principals, list):
        raise _refuse(path, f"{where} principals must be a list")
    names = {SOVEREIGN_PRINCIPAL}
    for principal_index, entry in enumerate(principals):
        principal_where = f"{where} principal {principal_index}"
        principal = _exact_fields(
            path,
            entry,
            where=principal_where,
            allowed=_PRINCIPAL_FIELDS,
            required=_PRINCIPAL_FIELDS,
        )
        name = principal["name"]
        if type(name) is not str or not _PRINCIPAL_NAME.fullmatch(name):
            raise _refuse(
                path,
                f"{principal_where} name must be a lowercase token of at most 64 "
                "characters matching [a-z][a-z0-9_-]*",
            )
        if name in names:
            raise _refuse(
                path,
                f"{principal_where} name is already used in {where}"
                + (" by the Sovereign" if name == SOVEREIGN_PRINCIPAL else ""),
            )
        names.add(name)
        identities = _identities(path, principal["identities"], where=principal_where)
        if sum(identity.scheme == API_KEY_SCHEME for identity in identities) > 1:
            raise _refuse(path, f"{principal_where} may list only one API key fingerprint")
        listed.append((name, identities))
    owners: dict[SenderIdentity, set[str]] = {}
    for name, identities in listed:
        for identity in identities:
            owners.setdefault(identity, set()).add(name)
    ambiguous = frozenset(identity for identity, names in owners.items() if len(names) > 1)
    return SovereignSection(
        did=did,
        document_sha256=document_sha256,
        principals=MappingProxyType(
            {
                identity: next(iter(names))
                for identity, names in owners.items()
                if identity not in ambiguous
            }
        ),
        ambiguous=ambiguous,
    )


def parse_sender_identities(raw: bytes, *, path: object) -> SenderIdentityRecord:
    """Parse and validate record bytes, or raise :class:`SenderIdentityRecordError`."""

    if len(raw) > MAX_SENDER_IDENTITIES_BYTES:
        raise _refuse(path, f"it exceeds {MAX_SENDER_IDENTITIES_BYTES} bytes")

    def refuse_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [key for key, _ in pairs]
        if len(set(keys)) != len(keys):
            raise _refuse(path, "a JSON object repeats a key")
        return dict(pairs)

    try:
        record = json.loads(raw.decode("utf-8"), object_pairs_hook=refuse_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _refuse(path, f"it is not valid JSON ({type(error).__name__})") from None
    if not isinstance(record, Mapping):
        raise _refuse(path, "it must be a JSON object")
    signature_fields = sorted(set(record) & set(_SIGNATURE_FIELDS))
    if signature_fields:
        raise _refuse(
            path,
            f"it carries {signature_fields}, but signed sender identity records "
            "are not supported yet, and an unverified signature is not evidence",
        )
    unknown = sorted(set(record) - set(_SIGNED_FIELDS))
    if unknown:
        raise _refuse(path, "it carries unknown fields")
    missing = sorted(set(_SIGNED_FIELDS) - set(record))
    if missing:
        raise _refuse(path, f"it is missing {missing}")
    if record["artifact_type"] != SENDER_IDENTITIES_TYPE:
        raise _refuse(path, f"artifact_type is not {SENDER_IDENTITIES_TYPE!r}")
    version = record["version"]
    # ``True == 1`` in Python; a JSON ``true`` is not version 1.
    if type(version) is not int or version != SENDER_IDENTITIES_VERSION:
        raise _refuse(path, "unsupported version")
    sovereigns = record["sovereigns"]
    if not isinstance(sovereigns, list):
        raise _refuse(path, "sovereigns must be a list")
    sections: dict[str, SovereignSection] = {}
    api_keys: set[SenderIdentity] = set()
    conflicts: set[SenderIdentity] = set()
    for index, value in enumerate(sovereigns):
        section = _section(path, value, index=index)
        if section.did in sections:
            raise _refuse(path, f"sovereign {index} repeats the DID of an earlier section")
        sections[section.did] = section
        keys = {identity for identity in section.principals if identity.scheme == API_KEY_SCHEME}
        conflicts.update(api_keys & keys)
        conflicts.update(
            identity for identity in section.ambiguous if identity.scheme == API_KEY_SCHEME
        )
        api_keys.update(keys)
    return SenderIdentityRecord(
        path=str(path),
        sha256=hashlib.sha256(canonical_sender_identities_bytes(record)).hexdigest(),
        sections=MappingProxyType(sections),
        conflicted_api_keys=frozenset(conflicts),
    )


def configured_sender_identities_path(
    *, environ: Mapping[str, str] | None = None
) -> Path:
    """The one record file a host reads: the configured path, else the default.

    A configured path must be absolute, so every process of a host reads the
    same file whatever its working directory. Set but empty is refused: a
    blanked-out path is not a request for the default.
    """

    env = os.environ if environ is None else environ
    configured = env.get(SENDER_IDENTITIES_PATH_ENV)
    if configured is None:
        return host_data_dir(environ=env) / DEFAULT_SENDER_IDENTITIES_FILENAME
    if not configured.strip():
        raise SenderIdentityRecordPathError(
            f"{SENDER_IDENTITIES_PATH_ENV} is set but empty; name the record, or "
            "unset it to use "
            f"{host_data_dir(environ=env) / DEFAULT_SENDER_IDENTITIES_FILENAME}"
        )
    path = Path(configured.strip()).expanduser()
    if not path.is_absolute():
        raise SenderIdentityRecordPathError(
            f"{SENDER_IDENTITIES_PATH_ENV}={configured!r} is not an absolute path"
        )
    return path


def agent_owned_record_roots(
    *,
    data_dir: Path,
    identity_export_override: Optional[Path],
    env: Mapping[str, str],
) -> list[tuple[str, Path]]:
    """The agent's own writable roots that the record must lie outside.

    Configuration validation and the runtime check both call this, with the
    environment the agent runs under, so they refuse exactly the same paths:
    the identity export directory resolves through
    ``identity_export_directory`` in both, process-wide overrides included.
    """

    # Imported here: the identity package imports the agent runtime, which
    # imports this package.
    from kestrel_sovereign.identity.protected_export import identity_export_directory

    return [
        ("data directory", data_dir),
        (
            "identity export directory",
            identity_export_directory(
                agent_data_dir=data_dir,
                per_agent_override=identity_export_override,
                env=env,
            ),
        ),
    ]


def refuse_agent_owned_record_path(
    record_path: Path,
    *,
    agent: str,
    agent_owned: Iterable[tuple[str, Path]],
    computer_use_allow: Iterable[str] = (),
    computer_use_deny: Iterable[str] = (),
) -> None:
    """Refuse a record path that one agent could write without the host.

    ``agent_owned`` names the agent's own roots (its data directory, its
    identity export directory). ``computer_use_allow`` and
    ``computer_use_deny`` are its computer-use path policy, matched as computer
    use matches them (globs included, deny wins), except that an allow entry
    also covers every spelling that may name the record, since the agent picks
    the spelling. The record governs
    who the Sovereign is, so a turn that could rewrite it could make any
    mailbox the Sovereign.
    """

    from kestrel_sovereign.features.computer_use.path_safety import match_allow_list

    def refuse(where: str) -> SenderIdentityRecordPathError:
        return SenderIdentityRecordPathError(
            f"sender identity record {record_path} lies inside agent {agent!r}'s "
            f"{where}, which a turn of that agent can write. Move the record and "
            f"set {SENDER_IDENTITIES_PATH_ENV} to a path outside every agent's "
            "data directory and computer-use allow-list"
        )

    for label, root in agent_owned:
        if paths_overlap_by_filesystem_identity(record_path, Path(root)):
            raise refuse(f"{label} {root}")
    allow = list(computer_use_allow)
    deny = list(computer_use_deny)
    for candidate in {record_path, Path(os.path.realpath(record_path))}:
        match = match_allow_list(candidate, allow, deny, allow_possible_aliases=True)
        if match.allowed:
            raise refuse(f"computer-use allow-list ({match.reason})")


def read_sender_identity_record(path: Path) -> SenderIdentityRecord:
    """Read and validate the record at ``path``.

    Synchronous file I/O: an event-loop caller runs it in a worker thread.
    Anything but a regular file is refused without being read, so a FIFO put
    in its place cannot block the reader.
    """

    try:
        raw = read_regular_file(path, max_bytes=MAX_SENDER_IDENTITIES_BYTES)
    except FileNotFoundError:
        raise SenderIdentityRecordMissing(
            f"no sender identity record at {path}"
        ) from None
    except NotARegularFileError:
        raise _refuse(path, "it is not a regular file") from None
    except OSError as error:
        raise _refuse(path, f"it cannot be read ({type(error).__name__})") from None
    return parse_sender_identities(raw, path=path)


__all__ = [
    "DEFAULT_SENDER_IDENTITIES_FILENAME",
    "MAX_SENDER_IDENTITIES_BYTES",
    "SENDER_IDENTITIES_PATH_ENV",
    "SENDER_IDENTITIES_TYPE",
    "SENDER_IDENTITIES_VERSION",
    "SOVEREIGN_PRINCIPAL",
    "SenderIdentity",
    "SenderIdentityRecord",
    "SenderIdentityRecordError",
    "SenderIdentityRecordMissing",
    "SenderIdentityRecordPathError",
    "SovereignSection",
    "canonical_sender_identities_bytes",
    "configured_sender_identities_path",
    "parse_sender_identities",
    "read_sender_identity_record",
    "agent_owned_record_roots",
    "refuse_agent_owned_record_path",
]
