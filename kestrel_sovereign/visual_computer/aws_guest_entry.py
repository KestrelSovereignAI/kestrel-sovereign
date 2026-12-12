"""Fixed stdin enrollment for the EC2 appliance, without a guest shell API."""

import asyncio
import base64
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import secrets
import stat
import sys

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from kestrel_sdk.computer_use import EnvironmentLease, EnvironmentRequest, SessionRequest
from kestrel_sdk.resources import ResourceError

from .aws_ec2_launch import APPLIANCE_BROWSER_REPOSITORY, ENROLLMENT_SIGNER_FILE, AwsEc2PilotWorker
from .aws_guest import AwsGuestBootstrap, GuestBrokerCertificates
from .worker_profile import IMAGE, LocalWorkerProfile


_DOMAIN = b"kestrel-ec2-guest-enrollment-v1\x00"
MAX_FRAME = 128 * 1024
RETIRE_FRAME = b'{"schema_version":1,"retire":true}\n'
_APPLIANCE_ROOT = Path("/usr/local/lib/kestrel-ec2")
_APPLIANCE_PRIVATE = Path("/run/kestrel-ec2")


class GuestConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    docker_socket: str
    claim_file: str
    approved_browser_image: str
    browser_image: str
    broker_image: str
    signer_public_key: str


class GuestEnrollment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    worker: AwsEc2PilotWorker
    request: EnvironmentRequest
    lease: EnvironmentLease
    session: SessionRequest
    credential: SecretStr = Field(repr=False)
    certificates: GuestBrokerCertificates = Field(repr=False)


def _decode(value: str, length: int | None = None) -> bytes:
    raw = base64.b64decode(value, validate=True)
    if length is not None and len(raw) != length:
        raise ValueError("invalid guest enrollment key material")
    return raw


def _frame(value: dict) -> bytes:
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode("ascii") + b"\n"


def _aad(guest: bytes, sender: bytes, nonce: bytes) -> bytes:
    return _DOMAIN + guest + sender + nonce


def _cipher(private, public: bytes, associated_data: bytes) -> ChaCha20Poly1305:
    shared = private.exchange(X25519PublicKey.from_public_bytes(public))
    return ChaCha20Poly1305(HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                                 info=associated_data).derive(shared))


def seal_enrollment(hello: bytes, payload: GuestEnrollment, signer: Ed25519PrivateKey) -> bytes:
    """Seal the exact native lease for the guest key on the original private channel."""
    value = json.loads(hello)
    if set(value) != {"schema_version", "guest_key"} or value["schema_version"] != 1:
        raise ValueError("invalid guest enrollment challenge")
    guest = _decode(value["guest_key"], 32)
    ephemeral = X25519PrivateKey.generate()
    sender = ephemeral.public_key().public_bytes_raw()
    nonce = secrets.token_bytes(12)
    associated_data = _aad(guest, sender, nonce)
    contents = payload.model_dump(mode="json", exclude={"credential"})
    contents["credential"] = payload.credential.get_secret_value()
    encrypted = _cipher(ephemeral, guest, associated_data).encrypt(nonce, _frame(contents), associated_data)
    signature = signer.sign(associated_data + encrypted)
    return _frame({name: base64.b64encode(data).decode("ascii") for name, data in
                   (("sender", sender), ("nonce", nonce), ("ciphertext", encrypted), ("signature", signature))})


def open_enrollment(frame: bytes, guest: X25519PrivateKey, signer: Ed25519PublicKey) -> GuestEnrollment:
    if len(frame) > MAX_FRAME or not frame.endswith(b"\n"):
        raise ValueError("invalid bounded guest enrollment frame")
    value = json.loads(frame)
    if set(value) != {"sender", "nonce", "ciphertext", "signature"}:
        raise ValueError("invalid guest enrollment fields")
    sender, nonce = _decode(value["sender"], 32), _decode(value["nonce"], 12)
    encrypted, signature = _decode(value["ciphertext"]), _decode(value["signature"], 64)
    associated_data = _aad(guest.public_key().public_bytes_raw(), sender, nonce)
    signer.verify(signature, associated_data + encrypted)
    return GuestEnrollment.model_validate_json(_cipher(guest, sender, associated_data)
                                               .decrypt(nonce, encrypted, associated_data))


async def serve(configuration: GuestConfiguration):
    """Accept one encrypted request and retire on stdin closure or lease expiry."""
    signer = Ed25519PublicKey.from_public_bytes(_decode(configuration.signer_public_key, 32))
    guest = X25519PrivateKey.generate()
    stream = asyncio.StreamReader(limit=MAX_FRAME)
    transport, _ = await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(stream), sys.stdin.buffer,
    )
    output = sys.stdout.buffer
    try:
        output.write(_frame({"schema_version": 1, "guest_key": base64.b64encode(
            guest.public_key().public_bytes_raw()).decode("ascii")}))
        output.flush()
        async with asyncio.timeout(30):
            first = await stream.readline()
        enrollment = open_enrollment(first, guest, signer)
        del first, guest
        bootstrap = AwsGuestBootstrap(
            docker_socket=configuration.docker_socket, claim_file=Path(configuration.claim_file),
            profile=LocalWorkerProfile(configuration.browser_image, configuration.broker_image,
                                       fixed_loopback_ports=True),
            approved_browser_image=configuration.approved_browser_image,
        )
        async with bootstrap.run(enrollment.worker, enrollment.request, enrollment.lease, enrollment.session,
                                 credential=enrollment.credential, certificates=enrollment.certificates,
                                 current=lambda: None):
            output.write(_frame({"schema_version": 1, "ready": True}))
            output.flush()
            remaining = (enrollment.session.expires_at - datetime.now(UTC)).total_seconds()
            try:
                async with asyncio.timeout(remaining):
                    if await stream.readline() not in {b"", RETIRE_FRAME}:
                        raise ValueError("guest enrollment received an unexpected additional frame")
            except TimeoutError:
                pass
        output.write(_frame({"schema_version": 1, "retired": True}))
        output.flush()
    finally:
        transport.close()


def _read_owner_file(path, limit):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise ValueError("guest enrollment configuration owner differs")
        data = source.read(limit + 1)
        if len(data) > limit:
            raise ValueError("guest enrollment configuration is too large")
        return data


def _appliance_configuration(root, private):
    facts = json.loads(_read_owner_file(root / "image-facts.json", 8192))
    signer = _read_owner_file(private / Path(ENROLLMENT_SIGNER_FILE).name, 45).decode("ascii").removesuffix("\n")
    _decode(signer, 32)
    if type(facts) is not dict or set(facts) != {"browser", "broker"}:
        raise ValueError("invalid installed guest image receipt")
    images = {}
    for role, fact in facts.items():
        if type(fact) is not dict or set(fact) != {"oci_index_digest", "loaded_arm64_config_digest"}:
            raise ValueError("invalid installed guest image receipt")
        images[role] = {}
        for name, digest in fact.items():
            repository = APPLIANCE_BROWSER_REPOSITORY if role == "browser" else "kestrel-visual-broker"
            image = f"{repository}@{digest}"
            if IMAGE.fullmatch(image) is None:
                raise ValueError("invalid installed guest image digest")
            images[role][name] = image
    return GuestConfiguration(
        docker_socket="/run/docker.sock",
        claim_file=str(private / "claim"),
        approved_browser_image=images["browser"]["oci_index_digest"],
        browser_image=images["browser"]["loaded_arm64_config_digest"],
        broker_image=images["broker"]["loaded_arm64_config_digest"],
        signer_public_key=signer,
    )


def main():
    if len(sys.argv) != 2:
        return 2
    try:
        setting = sys.argv[1]
        if setting == "--launched":
            configuration = _appliance_configuration(_APPLIANCE_ROOT, _APPLIANCE_PRIVATE)
        else:
            configuration = GuestConfiguration.model_validate_json(_read_owner_file(setting, 8192))
        asyncio.run(serve(configuration))
    except (OSError, TimeoutError, ValueError, TypeError, InvalidSignature, InvalidTag, ResourceError):
        # Guest protocol errors are opaque at the process boundary.
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
