"""Encrypted visual custody in the original agent database.

This repository is not an authority resolver. Every caller holds the host's
current capability/privacy operation. Original IDs survive cancellation and
unknown effects; records are never deleted merely because a lease expired.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretBytes
from kestrel_sdk.computer_use import (
    ActionReceipt, ActionRequest, ComputerSession, ControlRequest, DriverConnection,
    EnvironmentLease, EnvironmentQuote, EnvironmentRequest, ScreenFrame,
)
from kestrel_sdk.resources import ResourceConflict, ResourceError, ResourceNotFound, ResourceOutcomeUnknown, ResourceScope
from kestrel_sdk.security.aead import AEADCipher
from kestrel_sdk.security.encryption import get_fernet
from kestrel_sdk.security.exceptions import DecryptionError
from kestrel_sdk.storage.database.interface import TransactionError

from kestrel_sovereign.execution_custody import ExecutionAuthorityError, execution_commit_outcome
from kestrel_sovereign.security.envelope_keys import resolve_envelope_key
from kestrel_sovereign.storage.initialization_errors import repository_initialization_errors
from .step import PlanningRecord, StepIntent
from .runpod_quote_storage import _RunpodEnvironmentEnvelope
from .aws_ec2_state import AwsEc2FleetState
from .aws_ssm_custody import AwsSsmLeaseState


class CustodyIntegrityError(ResourceError):
    """Original encrypted custody cannot be verified; never replace its key."""


class _AcquisitionEnvelope(BaseModel):
    """Private value on the original row, never an independent authority."""
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)
    storage: SecretBytes = Field(exclude=True, repr=False)
    binding: SecretBytes | None = Field(default=None, exclude=True, repr=False)
    native_result: SecretBytes | None = Field(default=None, exclude=True, repr=False)

    def private_value(self):
        from kestrel_sdk.computer_use.acquisition import EnvironmentAcquisitionStorage
        EnvironmentAcquisitionStorage.deserialize_private(self.storage)
        # The canonical bounded non-cost phase reserves 1MiB before POST;
        # prepared native configuration has its separate small allowance.
        for value, limit in ((self.binding, 16384), (self.native_result, 1024*1024)):
            if value is not None and not 0 < len(value.get_secret_value()) <= limit:
                raise CustodyIntegrityError("original acquisition binding exceeds bounds")
        return {"schema_version": 1, "storage": base64.b64encode(self.storage.get_secret_value()).decode("ascii"),
            "binding": base64.b64encode(self.binding.get_secret_value()).decode("ascii") if self.binding is not None else None,
            "native_result": base64.b64encode(self.native_result.get_secret_value()).decode("ascii") if self.native_result is not None else None}

    @classmethod
    def from_private(cls, value):
        if type(value) is not dict or set(value) != {"schema_version", "storage", "binding", "native_result"} or type(value["schema_version"]) is not int or value["schema_version"] != 1:
            raise ValueError("invalid original acquisition envelope")
        if type(value["storage"]) is not str or len(value["storage"]) > 1398104:
            raise ValueError("invalid original acquisition storage bounds")
        for item, limit in ((value["binding"], 21848), (value["native_result"], 1398104)):
            if item is not None and (type(item) is not str or len(item) > limit):
                raise ValueError("invalid original acquisition binding bounds")
        result = cls(storage=SecretBytes(base64.b64decode(value["storage"], validate=True)),
            binding=SecretBytes(base64.b64decode(value["binding"], validate=True)) if value["binding"] is not None else None,
            native_result=SecretBytes(base64.b64decode(value["native_result"], validate=True)) if value["native_result"] is not None else None)
        result.private_value()
        return result


class CustodyRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = 0
    request: EnvironmentRequest
    session_id: str
    last_activity_at: datetime | None = None
    quote: EnvironmentQuote | None = None
    lease: EnvironmentLease | None = None
    connection: DriverConnection | None = None
    session: ComputerSession | None = None
    frame: ScreenFrame | None = None
    pending_control: ControlRequest | None = None
    last_control: ControlRequest | None = None
    control_receipt: ComputerSession | None = None
    retired_at: datetime | None = None
    retired_from: Literal["admitted", "quoted", "acquiring"] | None = None
    human_private: bool = False
    human_control_id: str | None = None
    human_control_epoch: int | None = None
    acquisition: _AcquisitionEnvelope | None = Field(default=None, exclude=True, repr=False)
    remote_environment: _RunpodEnvironmentEnvelope | None = Field(default=None, exclude=True, repr=False)
    aws_ssm: AwsSsmLeaseState | None = Field(default=None, exclude=True, repr=False)
    aws_ec2: AwsEc2FleetState | None = Field(default=None, exclude=True, repr=False)
    phase: Literal["retired", "admitted", "quoted", "acquiring", "leased", "opening", "active", "fenced", "unknown", "releasing", "released"] = "admitted"


class ActionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    channel: Literal["agent", "human"] = "agent"
    control_id: str | None = None
    request: ActionRequest
    receipt: ActionReceipt | None = None
    # Legacy receipt-less rows may already have dispatched; never replay them.
    dispatch_started: bool = True
    step_intent: StepIntent | None = None


class VisualCustodyRepository:
    def __init__(self, db, *, storage_id="visual-computer", max_requests=256, max_actions=4096):
        self.db, self.storage_id = db, storage_id
        self.max_requests, self.max_actions = max_requests, max_actions
        self._key = None
        self._original_results = {}
        self._initialization_lock = asyncio.Lock()

    async def ensure_initialized(self):
        if self._key is not None:
            return
        async with self._initialization_lock:
            if self._key is not None:
                return
            cipher = get_fernet()
            if cipher is None:
                raise CustodyIntegrityError("visual custody requires encryption")
            if self.db.owns_open_transaction is not False:
                raise ResourceConflict("visual custody requires an outermost transaction")
            with repository_initialization_errors(
                integrity_error=CustodyIntegrityError,
                unknown_message="visual custody initialization requires reconciliation",
            ):
                async with self.db.migration_lock("visual-computer-custody-v1"):
                    binary = "BYTEA" if self.db.backend_type == "postgres" else "BLOB"
                    for sql in (
                        f"CREATE TABLE IF NOT EXISTS visual_computer_private_records (owner TEXT NOT NULL, record_key TEXT NOT NULL, payload {binary} NOT NULL, PRIMARY KEY (owner, record_key))",
                        f"CREATE TABLE IF NOT EXISTS visual_computer_keys (key_id TEXT PRIMARY KEY, wrapped_key {binary} NOT NULL)",
                        "CREATE TABLE IF NOT EXISTS visual_computer_owners (owner TEXT PRIMARY KEY, generation BIGINT NOT NULL)",
                        f"CREATE TABLE IF NOT EXISTS visual_computer_requests (owner TEXT NOT NULL, request_id TEXT NOT NULL, session_key TEXT NOT NULL, payload {binary} NOT NULL, revision BIGINT NOT NULL, PRIMARY KEY (owner, request_id), UNIQUE(owner, session_key))",
                        f"CREATE TABLE IF NOT EXISTS visual_computer_actions (owner TEXT NOT NULL, session_key TEXT NOT NULL, action_id TEXT NOT NULL, payload {binary} NOT NULL, PRIMARY KEY (owner, session_key, action_id))",
                    ):
                        await self.db.execute(sql)
                    row = await self.db.fetchone("SELECT wrapped_key FROM visual_computer_keys WHERE key_id = ?", ("v1",))
                    key, new_envelope = resolve_envelope_key(
                        cipher, bytes(row[0]) if row is not None else None,
                        has_dependents=bool(await self.db.fetchone("SELECT 1 FROM visual_computer_requests LIMIT 1")) if row is None else False,
                        integrity_error=CustodyIntegrityError,
                        missing_message="original visual custody key is missing",
                        unavailable_message="original visual custody key is unavailable",
                        invalid_message="invalid visual custody envelope key",
                    )
                    if new_envelope is not None:
                        await self.db.execute("INSERT INTO visual_computer_keys (key_id, wrapped_key) VALUES (?, ?)", ("v1", new_envelope))
                    # These indexed flags are projections of authenticated
                    # payloads, never an independent authority/ownership store.
                    for table, column in (("visual_computer_requests", "released"),
                                          ("visual_computer_actions", "pending")):
                        if not await self.db.column_exists(table, column):
                            default = 0 if column == "released" else 1
                            await self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column} BIGINT NOT NULL DEFAULT {default}")
                            rows = await self.db.fetchall(f"SELECT * FROM {table}")
                            for item in rows:
                                if column == "released":
                                    owner, identity, _, payload = item[:4]
                                    record = self._open(owner, identity, payload, CustodyRecord, key=key)
                                    value = int(record.phase == "released" and record.lease is not None
                                                and record.lease.state == "released")
                                    await self.db.execute(f"UPDATE {table} SET released = ? WHERE owner = ? AND request_id = ?", (value, owner, identity))
                                else:
                                    owner, session_key, action_id, payload = item[:4]
                                    record = self._open_action(owner, f"{session_key}:{action_id}", payload, key=key)
                                    value = int(record.pending() if type(record) is PlanningRecord else record.receipt is None or record.receipt.outcome == "unknown")
                                    await self.db.execute(f"UPDATE {table} SET pending = ? WHERE owner = ? AND session_key = ? AND action_id = ?", (value, owner, session_key, action_id))
                    if not await self.db.column_exists("visual_computer_requests", "retired"):
                        await self.db.execute("ALTER TABLE visual_computer_requests ADD COLUMN retired BIGINT NOT NULL DEFAULT 0")
                        for owner, identity, payload in await self.db.fetchall("SELECT owner, request_id, payload FROM visual_computer_requests"):
                            original = self._open(owner, identity, payload, CustodyRecord, key=key)
                            if original.phase == "retired":
                                if not (self._retired(original) or self._retired_local_setup(original)):
                                    raise CustodyIntegrityError("invalid original acquisition retirement")
                                await self.db.execute("UPDATE visual_computer_requests SET retired = 1 WHERE owner = ? AND request_id = ?", (owner, identity))
                    # The original encrypted extension records remain forever. A
                    # session address permits live-capacity accounting only after
                    # authenticated migration; unscoped history stays charged.
                    if not await self.db.column_exists("visual_computer_private_records", "session_key"):
                        await self.db.execute("ALTER TABLE visual_computer_private_records ADD COLUMN session_key TEXT")
                        for owner, identity, payload in await self.db.fetchall("SELECT owner, record_key, payload FROM visual_computer_private_records"):
                            session_key = await self._private_session_projection(owner, identity, payload, key=key)
                            if session_key is not None:
                                await self.db.execute("UPDATE visual_computer_private_records SET session_key = ? WHERE owner = ? AND record_key = ?", (session_key, owner, identity))
                    await self.db.execute("CREATE INDEX IF NOT EXISTS visual_computer_private_sessions ON visual_computer_private_records (owner, session_key)")
                    await self.db.execute("CREATE INDEX IF NOT EXISTS visual_computer_live_requests ON visual_computer_requests (owner, released)")
                    await self.db.execute("CREATE INDEX IF NOT EXISTS visual_computer_retired_requests ON visual_computer_requests (owner, retired, released)")
                    await self.db.execute("CREATE INDEX IF NOT EXISTS visual_computer_pending_actions ON visual_computer_actions (owner, session_key, pending)")
                    await self.db.execute("DELETE FROM visual_computer_actions WHERE pending = 0 AND EXISTS (SELECT 1 FROM visual_computer_requests r WHERE r.owner = visual_computer_actions.owner AND r.session_key = visual_computer_actions.session_key AND r.released = 1)")
            self._key = key

    def _address(self, *parts, key=None):
        material = key or self._key
        if material is None:
            raise RuntimeError("visual custody is not initialized")
        return hmac.new(material, json.dumps(parts, ensure_ascii=True).encode(), hashlib.sha256).hexdigest()

    async def _private_session_projection(self, owner, identity, payload, *, key=None):
        """Authenticate existing human facts before projecting their parent.

        Unknown extension formats remain unscoped and charged. A corrupt AEAD
        envelope fails initialization rather than becoming uncharged history.
        This projection confers no grant and never changes the encrypted facts.
        """
        from .human import HumanRecord
        material = key or self._key
        try:
            plain = AEADCipher(material).decrypt(bytes(payload), aad=f"{owner}:{identity}".encode())
        except DecryptionError:
            raise CustodyIntegrityError("visual custody verification failed") from None
        try:
            value = HumanRecord.model_validate_json(plain)
        except ValueError:
            return None
        target = value.request or value.revocation
        if target is None:
            return None
        sid, cid = target.session_id, target.control_id
        if identity != self._address("private", sid, "human", cid, key=material):
            return None
        session_key = self._address("session", sid, key=material)
        row = await self.db.fetchone("SELECT request_id, payload FROM visual_computer_requests WHERE owner = ? AND session_key = ?", (owner, session_key))
        if row is None:
            return None
        parent = self._open(owner, row[0], row[1], CustodyRecord, key=material)
        expected_owner = self._address("owner", parent.request.scope.tenant_id,
            parent.request.scope.principal_id, parent.request.scope.agent_id, key=material)
        expected_consumer = self._address("human-consumer", parent.request.scope.model_dump_json(), sid, cid, key=material)
        if owner != expected_owner or parent.session_id != sid:
            return None
        for binding in (value.request, value.revocation,
                        value.lease.request if value.lease is not None else None,
                        value.tombstone.request if value.tombstone is not None else None):
            if binding is not None and (binding.session_id != sid or binding.control_id != cid
                    or binding.consumer_id != expected_consumer):
                return None
        for binding in (value.request, value.lease.request if value.lease is not None else None):
            if binding is not None and (binding.scope != parent.request.scope
                    or (parent.lease is not None and binding.lease_id != parent.lease.lease_id)
                    or (parent.session is not None and binding.driver_id != parent.session.driver_id)
                    or binding.control_epoch != target.control_epoch):
                return None
        if value.tombstone is not None and (value.tombstone.scope != parent.request.scope
                or (parent.lease is not None and value.tombstone.lease_id != parent.lease.lease_id)
                or (parent.session is not None and value.tombstone.driver_id != parent.session.driver_id)):
            return None
        return session_key

    def _owner(self, scope):
        scope = ResourceScope.model_validate(scope)
        return self._address("owner", scope.tenant_id, scope.principal_id, scope.agent_id)

    def _seal(self, owner, identity, value):
        # DriverConnection's generic dumps intentionally omit these secrets.
        # Their only serialization is this authenticated encrypted envelope.
        payload = value.model_dump(mode="json")
        if isinstance(value, CustodyRecord) and value.connection is not None:
            payload["connection"].update(endpoint=value.connection.endpoint.get_secret_value(),
                                         credential=value.connection.credential.get_secret_value())
        if isinstance(value, CustodyRecord) and value.acquisition is not None:
            payload["acquisition"] = value.acquisition.private_value()
        if isinstance(value, CustodyRecord) and value.remote_environment is not None:
            payload["remote_environment"] = value.remote_environment.private_value()
        if isinstance(value, CustodyRecord) and value.aws_ssm is not None:
            payload["aws_ssm"] = value.aws_ssm.model_dump(mode="json")
        if isinstance(value, CustodyRecord) and value.aws_ec2 is not None:
            payload["aws_ec2"] = value.aws_ec2.model_dump(mode="json")
        return AEADCipher(self._key).encrypt(json.dumps(payload).encode(), aad=f"{owner}:{identity}".encode())

    def _open(self, owner, identity, payload, model, *, key=None):
        try:
            plain = AEADCipher(key or self._key).decrypt(bytes(payload), aad=f"{owner}:{identity}".encode())
            value = json.loads(plain)
            if type(value) is not dict:
                raise ValueError("visual custody requires an object")
            acquisition = None
            remote_environment = None
            if model is CustodyRecord and "acquisition" in value:
                acquisition = _AcquisitionEnvelope.from_private(value.pop("acquisition"))
            if model is CustodyRecord and "remote_environment" in value:
                remote_environment = _RunpodEnvironmentEnvelope.from_private(value.pop("remote_environment"))
            record = model.model_validate_json(json.dumps(value))
            if remote_environment is not None:
                record.remote_environment = remote_environment
            if acquisition is not None:
                record.acquisition = acquisition
                self._validate_acquisition_record(record)
            if model is CustodyRecord:
                self._validate_remote_record(record)
                if record.aws_ssm is not None:
                    record.aws_ssm.require_lease(record)
                if record.aws_ec2 is not None:
                    record.aws_ec2.require_record(record)
            return record
        except (DecryptionError, ValueError, TypeError, KeyError, ResourceConflict):
            raise CustodyIntegrityError("visual custody verification failed") from None

    @staticmethod
    def _validate_remote_record(record):
        remote = record.remote_environment
        if remote is None:
            return
        if record.quote is None or remote.capabilities != record.quote.capabilities:
            raise CustodyIntegrityError('Original remote quote capabilities absent or changed')
        if record.acquisition is None:
            if record.phase not in {'quoted', 'retired'} or remote.prepared is not None:
                raise CustodyIntegrityError('Original remote quote requires native acquisition custody')
            return
        from kestrel_sdk.computer_use.acquisition import EnvironmentAcquisitionStorage
        import hashlib
        storage = EnvironmentAcquisitionStorage.deserialize_private(record.acquisition.storage)
        correlation = remote.prepared
        if correlation is not None and (storage.preparation is None
                or correlation.plan_sha256 != remote.plan_digest
                or hashlib.sha256(storage.preparation.create_payload.get_secret_value()).hexdigest() != correlation.create_sha256
                or hashlib.sha256(storage.preparation.worker_identity.get_secret_value()).hexdigest() != correlation.worker_identity_sha256):
            raise CustodyIntegrityError('Original remote preparation correlation differs')

    @staticmethod
    def _validate_acquisition_record(record):
        from kestrel_sdk.computer_use.acquisition import EnvironmentAcquisitionStorage
        if record.acquisition is None:
            return
        if record.quote is None:
            raise CustodyIntegrityError("original acquisition quote absent")
        checkpoint = EnvironmentAcquisitionStorage.deserialize_private(record.acquisition.storage).checkpoint
        checkpoint.require_original(record.request, record.quote)
        derivatives = (record.connection, record.session, record.frame, record.pending_control,
            record.last_control, record.control_receipt)
        human_effects = (record.human_private or record.human_control_id is not None
            or record.human_control_epoch is not None)
        if checkpoint.state in {"unprepared", "prepared"}:
            if (record.phase not in {"quoted", "retired"} or record.lease is not None
                    or human_effects or any(value is not None for value in derivatives)):
                raise CustodyIntegrityError("undispatched original acquisition has effect facts")
        elif record.phase in {"admitted", "quoted", "retired"}:
            raise CustodyIntegrityError("original dispatch cannot become unacquired")
        if checkpoint.lease is None and (record.lease is not None or human_effects
                or any(value is not None for value in derivatives)):
            raise CustodyIntegrityError("original acquisition has no authenticated resource fact")
        if checkpoint.lease is not None:
            if record.acquisition.native_result is None:
                raise CustodyIntegrityError("original acquisition native phase absent")
            if record.lease is None or any(getattr(record.lease, name) != getattr(checkpoint.lease, name)
                    for name in ("lease_id", "request_id", "quote_id", "scope", "provider_id", "location", "expires_at", "provider_resource_id")):
                raise CustodyIntegrityError("original acquisition resource identity changed")

    @asynccontextmanager
    async def _transaction(self, guard=None, *, write=True):
        await self.ensure_initialized()
        if self.db.owns_open_transaction is not False:
            raise ResourceConflict("visual custody requires an outermost transaction")
        try:
            async with self.db.transaction(immediate=write):
                if guard:
                    guard()
                yield
                if guard:
                    guard()
        except Exception as error:
            if execution_commit_outcome(error) is not None:
                raise ResourceOutcomeUnknown("visual custody commit requires reconciliation") from error
            if isinstance(error, TransactionError) and isinstance(error.__cause__, ResourceError):
                raise error.__cause__ from None
            raise

    async def admit(self, scope, record, guard):
        async with self._transaction(guard):
            owner = self._owner(scope)
            await self._lock_owner(owner)
            previous = await self.db.fetchone("SELECT payload FROM visual_computer_requests WHERE owner = ? AND request_id = ?", (owner, record.request.request_id))
            if previous:
                stored = self._open(owner, record.request.request_id, previous[0], CustodyRecord)
                if stored.request.digest() != record.request.digest():
                    raise ResourceConflict("request ID already identifies different constraints")
                return stored
            count = await self.db.fetchone("SELECT COUNT(*) FROM visual_computer_requests r WHERE owner = ? AND ((released = 0 AND retired = 0) OR EXISTS (SELECT 1 FROM visual_computer_actions a WHERE a.owner = r.owner AND a.session_key = r.session_key AND a.pending = 1))", (owner,))
            if count[0] >= self.max_requests:
                raise ResourceConflict("visual custody request capacity exhausted")
            await self.db.execute("INSERT INTO visual_computer_requests (owner, request_id, session_key, payload, revision) VALUES (?, ?, ?, ?, 0)",
                (owner, record.request.request_id, self._address("session", record.session_id), self._seal(owner, record.request.request_id, record)))
        return record

    async def get(self, scope, *, request_id=None, session_id=None, guard=None):
        async with self._transaction(guard, write=False):
            owner = self._owner(scope)
            if request_id is not None:
                row = await self.db.fetchone("SELECT request_id, payload FROM visual_computer_requests WHERE owner = ? AND request_id = ?", (owner, request_id))
            else:
                row = await self.db.fetchone("SELECT request_id, payload FROM visual_computer_requests WHERE owner = ? AND session_key = ?", (owner, self._address("session", session_id)))
            if row is None:
                raise ResourceNotFound("visual custody not found")
            return self._open(owner, row[0], row[1], CustodyRecord)

    async def _accepted_acquisition(self, scope, custody, lease, guard):
        """Read the exact ACKed row under fresh ordinary original admission.

        A returned provider DTO cannot replace a checkpoint, revive a row or
        overwrite a concurrently advanced revision. This is no late-write path.
        """
        from .storage_acquisition import _CoreAcquisitionCustody
        if type(custody) is not _CoreAcquisitionCustody:
            raise ResourceConflict('original host acquisition custody required')
        proof = custody._accepted(self, scope, lease)
        root, ack = proof.root, proof.ack
        async with self._transaction(guard, write=False):
            owner = self._owner(scope)
            row = await self.db.fetchone('SELECT payload, revision, session_key, released, retired FROM visual_computer_requests WHERE owner = ? AND request_id = ?',
                (owner, custody._record.request.request_id))
            if (row is None or root._identity != (owner, custody._record.request.request_id, row[2])
                    or bytes(row[0]) != ack.entry.values[0] or row[1] != ack.entry.values[1]
                    or row[3] != 0 or row[4] != 0):
                raise ResourceConflict('original acquisition checkpoint changed; reconcile')
            current = self._open(owner, custody._record.request.request_id, row[0], CustodyRecord)
            if (current.phase != 'leased' or current.session_id != custody._record.session_id
                    or current.lease is None or current.lease.model_dump_json().encode() != proof.lease_json):
                raise ResourceConflict('original accepted acquisition facts differ')
            return current

    async def save(self, scope, record, guard=None):
        return await self._save(scope, record, guard)

    async def advance_aws_ssm(self, scope, record, next_state, *, guard):
        if type(next_state) is not AwsSsmLeaseState or guard is None:
            raise ResourceConflict("original guarded SSM lease transition required")
        return await self._save(scope, record, guard, aws_ssm=AwsSsmLeaseState.model_validate(next_state))

    async def advance_aws_ec2(self, scope, record, next_state, *, guard, lease=None, phase=None):
        if type(next_state) is not AwsEc2FleetState or guard is None:
            raise ResourceConflict("original guarded EC2 Fleet transition required")
        return await self._save(scope, record, guard, aws_ec2=AwsEc2FleetState.model_validate(next_state),
                                ec2_lease=lease, ec2_phase=phase)

    async def _save(self, scope, record, guard, *, aws_ssm=None, aws_ec2=None, ec2_lease=None, ec2_phase=None):
        async with self._transaction(guard):
            owner = self._owner(scope)
            await self._lock_owner(owner)
            original = await self.db.fetchone("SELECT payload FROM visual_computer_requests WHERE owner = ? AND request_id = ?", (owner, record.request.request_id))
            if original is None:
                raise ResourceNotFound("visual custody not found")
            previous = self._open(owner, record.request.request_id, original[0], CustodyRecord)
            if previous.request != record.request or previous.session_id != record.session_id:
                raise ResourceConflict("original visual custody identity changed")
            if previous.acquisition != record.acquisition:
                raise ResourceConflict("original acquisition requires its native checkpoint CAS")
            if previous.remote_environment != record.remote_environment:
                raise ResourceConflict("original remote environment requires its current native quote CAS")
            if previous.aws_ssm != record.aws_ssm:
                raise ResourceConflict("original SSM lease requires its own custody transition")
            if previous.aws_ec2 != record.aws_ec2:
                raise ResourceConflict("original EC2 Fleet requires its own custody transition")
            if aws_ec2 is not None:
                if previous != record or previous.phase not in {"quoted", "acquiring", "releasing"}:
                    raise ResourceConflict("original Core lease changed before the EC2 transition")
                aws_ec2.require_successor(previous.aws_ec2, releasing=previous.phase == "releasing")
                expected_phase = ("acquiring" if aws_ec2.stage == "template_pending" else
                                  "leased" if aws_ec2.stage == "worker_ready" else None)
                if (ec2_phase != expected_phase or
                        (previous.phase == "quoted") != (ec2_phase == "acquiring")):
                    raise ResourceConflict("original EC2 transition and lease phase differ")
            if aws_ssm is not None:
                if (previous.phase not in {"leased", "opening", "releasing"}
                        or previous != record):
                    raise ResourceConflict("original Core lease changed before the SSM transition")
                aws_ssm.require_lease(previous)
                aws_ssm.require_successor(previous.aws_ssm, releasing=previous.phase == "releasing",
                    fleet_retired=previous.aws_ec2 is not None and previous.aws_ec2.stage == "retired")
            if previous.remote_environment is not None and previous.quote != record.quote:
                raise ResourceConflict('Original remote quote cannot be repriced')
            self._validate_acquisition_record(record)
            self._validate_remote_record(record)
            if previous.phase == "retired":
                if record != previous:
                    raise ResourceConflict("retired visual custody is immutable")
                return
            if record.phase == "retired":
                raise ResourceConflict("retirement requires original never-acquired CAS")
            if previous.phase == "releasing" and record.phase not in {"releasing", "released"}:
                raise ResourceConflict("physical release intent cannot reopen a visual session")
            if previous.phase not in {"admitted", "quoted"} and record.phase in {"admitted", "quoted"}:
                raise ResourceConflict("possible acquisition cannot become unacquired")
            released = record.phase == "released" and record.lease is not None and record.lease.state == "released"
            if record.phase == "released" and not released:
                raise ResourceConflict("release requires verified physical lease retirement")
            if released and previous.aws_ssm is not None and not previous.aws_ssm.retired:
                raise ResourceConflict("release requires original SSM and EC2 retirement receipts")
            if previous.phase == "released" and record != previous:
                raise ResourceConflict("released visual custody is immutable")
            if released:
                # Retain exact constraints, original lease and session identity;
                # remove obsolete private connection/frame/control derivatives.
                record.connection = record.frame = record.pending_control = None
                record.last_control = record.control_receipt = None
            updated = record.model_copy(update={"revision": record.revision + 1})
            if aws_ssm is not None:
                updated.aws_ssm = aws_ssm
            if aws_ec2 is not None:
                updated.aws_ec2 = aws_ec2
                if ec2_lease is not None:
                    updated.lease = ec2_lease
                if ec2_phase is not None:
                    updated.phase = ec2_phase
            if updated.aws_ec2 is not None:
                updated.aws_ec2.require_record(updated)
            count = await self.db.execute("UPDATE visual_computer_requests SET payload = ?, revision = revision + 1, released = ? WHERE owner = ? AND request_id = ? AND revision = ?", (self._seal(owner, record.request.request_id, updated), int(released), owner, record.request.request_id, record.revision))
            if count != 1:
                raise ResourceConflict("visual custody changed concurrently; reconcile")
            if released:
                await self.db.execute("DELETE FROM visual_computer_actions WHERE owner = ? AND session_key = ? AND pending = 0", (owner, self._address("session", record.session_id)))
        record.revision += 1
        if aws_ssm is not None:
            record.aws_ssm = aws_ssm
        if aws_ec2 is not None:
            record.aws_ec2, record.lease, record.phase = updated.aws_ec2, updated.lease, updated.phase

    @staticmethod
    def _unacquired(record):
        from kestrel_sdk.computer_use.acquisition import EnvironmentAcquisitionStorage
        no_dispatch = record.acquisition is None or EnvironmentAcquisitionStorage.deserialize_private(record.acquisition.storage).checkpoint.state in {"unprepared", "prepared"}
        return (no_dispatch and record.phase in {"admitted", "quoted"} and not record.human_private
            and record.human_control_id is None and record.human_control_epoch is None
            and all(value is None for value in (
            record.lease, record.connection, record.session, record.frame, record.pending_control,
            record.last_control, record.control_receipt, record.retired_at, record.retired_from)))

    @staticmethod
    def _retired(record):
        return (record.phase == "retired" and record.retired_at is not None
            and record.retired_at.tzinfo is not None and record.retired_from in {"admitted", "quoted"}
            and not record.human_private and record.human_control_id is None and record.human_control_epoch is None
            and all(value is None for value in (record.lease, record.connection, record.session,
                record.frame, record.pending_control, record.last_control, record.control_receipt)))

    @staticmethod
    def _retired_local_setup(record):
        return (record.phase == "retired" and record.retired_from == "acquiring"
            and record.retired_at is not None and record.retired_at.tzinfo is not None
            and record.acquisition is None and record.remote_environment is None
            and not record.human_private and record.human_control_id is None and record.human_control_epoch is None
            and all(value is None for value in (record.lease, record.connection, record.session,
                record.frame, record.pending_control, record.last_control, record.control_receipt)))

    async def _retire_failed_local_setup(self, scope, record, original, *, at, guard):
        """CAS verified original post-effect cleanup without fabricating a lease.

        This differs from never-acquired retirement. The current Runtime has
        joined the original Future and physical closer. Same-map custody stays
        retained until this exact transaction acknowledges.
        """
        from .local_worker import _OriginalLocalWorkerSetup
        if guard is None or type(original) is not _OriginalLocalWorkerSetup or original._host._runtime.repository is not self:
            raise ResourceConflict("original local setup retirement owner required")
        original._require_retirement(record, failed=True)
        if at.tzinfo is None or at.utcoffset() is None:
            raise ValueError("retirement time must be aware")
        async with self._transaction(guard):
            owner = self._owner(scope)
            await self._lock_owner(owner)
            row = await self.db.fetchone("SELECT payload FROM visual_computer_requests WHERE owner = ? AND request_id = ?", (owner, record.request.request_id))
            if row is None:
                raise ResourceNotFound("original visual custody not found")
            current = self._open(owner, record.request.request_id, row[0], CustodyRecord)
            original._require_retirement(current, failed=True)
            if current != record or current.request.scope != scope or current.phase != "acquiring":
                raise ResourceConflict("original local setup retirement changed concurrently")
            if (current.lease is not None or current.connection is not None or current.session is not None
                    or current.frame is not None or current.pending_control is not None
                    or current.last_control is not None or current.control_receipt is not None
                    or current.human_private or current.human_control_id is not None
                    or current.human_control_epoch is not None
                    or await self.db.fetchone("SELECT 1 FROM visual_computer_actions WHERE owner = ? AND session_key = ? LIMIT 1", (owner, self._address("session", record.session_id)))):
                raise ResourceConflict("original local setup has other durable custody")
            retired = current.model_copy(update={"phase": "retired", "retired_from": "acquiring",
                "retired_at": at, "revision": current.revision + 1})
            count = await self.db.execute("UPDATE visual_computer_requests SET payload = ?, revision = revision + 1, retired = 1 WHERE owner = ? AND request_id = ? AND revision = ? AND released = 0 AND retired = 0", (self._seal(owner, record.request.request_id, retired), owner, record.request.request_id, current.revision))
            if count != 1:
                raise ResourceConflict("original local setup retirement changed concurrently")
        return retired

    async def retire_unacquired(self, scope, record, *, at, guard=None):
        """CAS exact original pre-acquisition facts; never claim physical release.

        Authenticated admitted/quoted phases precede the canonical acquiring CAS.
        Legacy rows with any possible-effect facts/actions remain charged.
        """
        if at.tzinfo is None or at.utcoffset() is None:
            raise ValueError("retirement time must be aware")
        async with self._transaction(guard):
            owner = self._owner(scope)
            await self._lock_owner(owner)
            row = await self.db.fetchone("SELECT payload FROM visual_computer_requests WHERE owner = ? AND request_id = ?", (owner, record.request.request_id))
            if row is None:
                raise ResourceNotFound("original visual custody not found")
            original = self._open(owner, record.request.request_id, row[0], CustodyRecord)
            if original.request != record.request or original.session_id != record.session_id:
                raise ResourceConflict("retirement differs from original custody")
            if self._retired(original):
                return original
            actions = await self.db.fetchone("SELECT 1 FROM visual_computer_actions WHERE owner = ? AND session_key = ? LIMIT 1", (owner, self._address("session", record.session_id)))
            if original.revision != record.revision or not self._unacquired(original) or actions:
                raise ResourceConflict("possible acquisition retains original custody")
            retired = original.model_copy(update={"phase":"retired", "retired_at":at,
                "retired_from":original.phase, "revision":original.revision+1})
            count = await self.db.execute("UPDATE visual_computer_requests SET payload = ?, revision = revision + 1, retired = 1 WHERE owner = ? AND request_id = ? AND revision = ? AND released = 0 AND retired = 0", (self._seal(owner, record.request.request_id, retired), owner, record.request.request_id, original.revision))
            if count != 1:
                raise ResourceConflict("original retirement changed concurrently")
            return retired

    @asynccontextmanager
    async def original_acquisition_result(self, scope, record, request, quote, *, guard, runtime_custody=None):
        """Reserve the exact existing quoted row; allocate its attempt only once.

        Legacy possible-effect phases are not a new acquisition opportunity.
        Capture and each CAS finish before yielding to a native producer.
        """
        from kestrel_sovereign.storage.original_acquisition_result import (
            _AcceptedAcquisitionResult, _OriginalAcquisitionResult,
        )
        from .storage_acquisition import (
            _CoreAcquisitionAttempt, _CoreAcquisitionCustody, _RUNTIME_ACQUISITION_RESTRICTION,
        )
        # A provider's inherited invocation cannot request a fresh native
        # acquisition under another row or a forwarding guard in a child Task.
        # Independently admitted Tasks do not inherit this restriction.
        if _RUNTIME_ACQUISITION_RESTRICTION.get() is not None:
            raise ExecutionAuthorityError('Original runtime provider invocation already owns acquisition')
        # A closed SDK operation/root cannot shed the SAME original runtime
        # invocation restriction by requesting another genuine acceptance.
        # This is task/repository/consumer lineage, never a stale-row blacklist.
        identity = (self._owner(scope), request.request_id, self._address('session', record.session_id))
        for accepted, retained in tuple(self._original_results.items()):
            if (type(accepted) is _AcceptedAcquisitionResult
                    and accepted.runtime_custody is not None
                    and (accepted.task is asyncio.current_task()
                        or accepted.identity == identity or accepted.guard is guard)):
                if type(retained) is not _OriginalAcquisitionResult or retained._acceptance is not accepted:
                    raise ExecutionAuthorityError('Original runtime acquisition registration differs')
                retained._require_registered()
                accepted.runtime_custody._require_invocation(retained)
                raise ExecutionAuthorityError('Original runtime provider invocation already owns acquisition')
        if runtime_custody is not None:
            if type(runtime_custody) is not _CoreAcquisitionCustody:
                raise ExecutionAuthorityError('Exact original runtime acquisition consumer required')
            runtime_custody._require_issuing(self, scope, record)
        from kestrel_sovereign.execution_sync_http import _check_sync_restriction
        def checked_guard():
            _check_sync_restriction(guard)
        result = acceptance = None
        original_failure = None
        try:
            async with self._transaction(checked_guard, write=False):
                owner = self._owner(scope)
                row = await self.db.fetchone("SELECT session_key, payload, revision, released, retired FROM visual_computer_requests WHERE owner = ? AND request_id = ?", (owner, request.request_id))
                if row is None:
                    raise ResourceNotFound("original acquisition request absent")
                original = self._open(owner, request.request_id, row[1], CustodyRecord)
                if (request.scope != scope or original.request != request or original.quote != quote
                        or original.session_id != record.session_id or original.revision != record.revision
                        or original.revision != row[2] or row[0] != self._address("session", record.session_id)
                        or original != record or row[3] or row[4]
                        or (original.acquisition is None and (original.phase != 'quoted' or not self._unacquired(original)))):
                    raise ResourceConflict("original acquisition custody differs or may already have dispatched")
                plain = AEADCipher(self._key).decrypt(bytes(row[1]), aad=f'{owner}:{request.request_id}'.encode())
                acceptance = _AcceptedAcquisitionResult(asyncio.current_task(),
                    (owner, request.request_id, row[0]), bytes(row[1]), plain, row[2], guard, runtime_custody)
                self._original_results[acceptance] = None
                result = _OriginalAcquisitionResult(self, acceptance)
            from kestrel_sovereign.storage.db.sqlite import SQLiteBackend
            backend = self.db.backend
            if type(backend) is SQLiteBackend:
                result._sqlite_relation = await backend._read_original_signal_outcome_relation(result, capture=True)
                if result._sqlite_relation is None:
                    raise CustodyIntegrityError("original acquisition requires its plain native relation")
            else:
                result._postgres_relation = await backend._capture_original_signal_outcome_relation(result)
            result._query, result._match_query = result._fixed_queries()
            await result.allocate(request, quote)
            attempt = _CoreAcquisitionAttempt(result)
            if runtime_custody is not None:
                runtime_custody._bind_original_attempt(attempt)
            yield attempt
        except BaseException as error:
            original_failure = error
            raise
        finally:
            if result is not None:
                try:
                    await result.aclose()
                    if runtime_custody is not None:
                        result._require_registered()
                        runtime_custody._require_invocation(result)
                        result._require_close_owner()
                        if (result._phase != 'closed' or not result._closed.done()
                                or result in result._backend._original_result_holds):
                            raise ExecutionAuthorityError('Original runtime acquisition physical retirement absent')
                        self._original_results.pop(acceptance)
                except BaseException as cleanup:
                    if original_failure is None:
                        raise
                    from kestrel_sovereign.execution_custody import execution_terminal_error
                    raise execution_terminal_error(original_failure, cleanup,
                        retain_originals=True, isolate_control_originals=True)
            elif acceptance is not None:
                self._original_results.pop(acceptance, None)

    @asynccontextmanager
    async def _current_runpod_quote(self, operation):
        from .runpod_environment import _OriginalRunpodQuote
        from kestrel_sovereign.storage.current_runpod_quote import (
            _AcceptedCurrentQuote, _CurrentRunpodQuoteMutation,
        )
        from .runpod_lifecycle import _OriginalRunpodInspect, _OriginalRunpodRelease
        lifecycle = type(operation) in (_OriginalRunpodInspect, _OriginalRunpodRelease)
        if type(operation) is not _OriginalRunpodQuote and not lifecycle:
            raise CustodyIntegrityError('Exact original current environment operation required')
        operation._check_original()
        root = acceptance = None
        try:
            record, scope = operation._record, operation._record.request.scope
            async with self._transaction(operation._check_original, write=False):
                owner = self._owner(scope)
                row = await self.db.fetchone('SELECT session_key, payload, revision, released, retired FROM visual_computer_requests WHERE owner = ? AND request_id = ?',
                    (owner, record.request.request_id))
                if row is None:
                    raise ResourceNotFound('Original quote request absent')
                original = self._open(owner, record.request.request_id, row[1], CustodyRecord)
                invalid = (original != record or row[2] != record.revision or row[3] or row[4]
                        or row[0] != self._address('session', record.session_id))
                if lifecycle:
                    invalid = invalid or (original.remote_environment is None or original.quote is None
                        or original.lease is None or original.lease.provider_resource_id != operation._pod_id
                        or original.phase in {"released", "retired"})
                else:
                    invalid = invalid or (original.phase != 'admitted' or original.quote is not None
                        or original.acquisition is not None or original.remote_environment is not None)
                if invalid:
                    raise ResourceConflict('Original quote row changed or already quoted')
                plain = AEADCipher(self._key).decrypt(bytes(row[1]), aad=f'{owner}:{record.request.request_id}'.encode())
                acceptance = _AcceptedCurrentQuote(operation, asyncio.current_task(),
                    (owner, record.request.request_id, row[0]), bytes(row[1]), plain, row[2])
                self._original_results[acceptance] = None
                root = _CurrentRunpodQuoteMutation(self, acceptance)
            from kestrel_sovereign.storage.db.sqlite import SQLiteBackend
            if type(self.db.backend) is SQLiteBackend:
                root._sqlite_relation = await self.db.backend._read_original_signal_outcome_relation(root, capture=True)
                if root._sqlite_relation is None:
                    raise CustodyIntegrityError('Current quote requires its original native relation')
            else:
                root._postgres_relation = await self.db.backend._capture_original_signal_outcome_relation(root)
            root._query, root._match_query = root._fixed_queries()
            root.check_current()
            yield root
        finally:
            if root is not None:
                root.close()
            elif acceptance is not None:
                self._original_results.pop(acceptance, None)

    async def _accepted_runpod_quote(self, scope, operation, quote):
        return await self._accepted_current_runpod(scope, operation, quote)

    async def _accepted_runpod_lifecycle(self, scope, operation, lease):
        return await self._accepted_current_runpod(scope, operation, lease, lifecycle=True)

    async def _accepted_current_runpod(self, scope, operation, value, *, lifecycle=False):
        from .runpod_environment import _OriginalRunpodQuote
        from kestrel_sovereign.storage.current_runpod_quote import _CurrentQuoteAck, _CurrentRunpodQuoteMutation
        from kestrel_sovereign._async_ownership import OwnedTaskAdmission
        from .runpod_lifecycle import _OriginalRunpodInspect, _OriginalRunpodRelease
        expected = (_OriginalRunpodInspect, _OriginalRunpodRelease) if lifecycle else (_OriginalRunpodQuote,)
        if type(operation) not in expected:
            raise ResourceConflict('Original current environment operation required')
        operation._require_origin()
        ack, root = operation._ack, operation._mutation
        if (type(root) is not _CurrentRunpodQuoteMutation or type(ack) is not _CurrentQuoteAck
                or root._repository is not self or root._phase != 'closed' or not root._closed.done()
                or ack is not root._ack or ack is not root._registration.ack
                or ack.owner is not root or ack.entry is not root._entry
                or ack.writer is not root._writer_admission or type(ack.writer) is not OwnedTaskAdmission
                or ack.writer.task is None or not ack.writer.task.done() or ack.writer.task.cancelled()
                or not (ack.sqlite_connection is root._backing or any(value.acknowledged for value in ack.acknowledgments))
                or value != (operation._lease if lifecycle else operation._quote)
                or scope != operation._record.request.scope):
            raise ResourceConflict('Original current quote native ACK absent or changed')
        async with self._transaction(operation._check_original, write=False):
            owner, request_id, session_key = root._identity
            if owner != self._owner(scope):
                raise ResourceConflict('Original current quote owner differs')
            row = await self.db.fetchone('SELECT payload, revision, session_key, released, retired FROM visual_computer_requests WHERE owner = ? AND request_id = ?', (owner, request_id))
            if (row is None or bytes(row[0]) != ack.entry.values[0] or row[1] != ack.entry.values[1]
                    or row[2] != session_key or row[3] or row[4]):
                raise ResourceConflict('Original quote checkpoint changed; reconcile')
            current = self._open(owner, request_id, row[0], CustodyRecord)
            if current.remote_environment is None:
                raise ResourceConflict('Original current environment facts absent')
            if lifecycle:
                if current.lease != value or current.remote_environment != operation._projection:
                    raise ResourceConflict('Original lifecycle facts differ')
            elif current.phase != 'quoted' or current.quote != value:
                raise ResourceConflict('Original quoted facts differ')
            return current

    @asynccontextmanager
    async def original_action_result(self, scope, session, request, *, guard):
        """Capture one existing prepared row before dispatch, never across IO."""
        from kestrel_sovereign.storage.original_action_result import _OriginalActionResult, _AcceptedActionResult
        from .dispatch import _ORIGIN
        result = acceptance = None
        try:
            async with self._transaction(guard, write=False):
                owner, session_key = self._owner(scope), self._address("session", session.session_id)
                if session.scope != scope or request.session_id != session.session_id:
                    raise ResourceConflict("original action result session differs")
                row = await self.db.fetchone("SELECT payload FROM visual_computer_actions WHERE owner = ? AND session_key = ? AND action_id = ?", (owner, session_key, request.action_id))
                if row is None:
                    raise ResourceNotFound("original prepared action absent")
                stored = self._open(owner, f"{session_key}:{request.action_id}", row[0], ActionRecord)
                parent = await self.db.fetchone("SELECT request_id, payload FROM visual_computer_requests WHERE owner = ? AND session_key = ?", (owner, session_key))
                original_session = self._open(owner, parent[0], parent[1], CustodyRecord) if parent else None
                if original_session is None or original_session.session != session or request.control_epoch != session.control_epoch:
                    raise ResourceConflict("original action result custody session differs")
                origin = _ORIGIN.get()
                if (stored.channel != "agent" or stored.control_id is not None
                        or stored.request != request or stored.receipt is not None or stored.dispatch_started
                        or origin is None or origin.session != session):
                    raise ResourceConflict("original prepared action result differs")
                acceptance = _AcceptedActionResult(asyncio.current_task(), origin,
                    (owner,session_key,request.action_id), bytes(row[0]), stored.model_dump_json())
                self._original_results[acceptance] = None
                result = _OriginalActionResult(self, origin, owner, session_key, row[0], stored, admission=acceptance)
            await self._capture_original_action_relation(result, guard)
            yield result
        finally:
            if result is not None:
                result.close()
            elif acceptance is not None:
                self._original_results.pop(acceptance, None)

    async def _capture_original_action_relation(self, result, guard):
        from kestrel_sovereign.storage.db.sqlite import SQLiteBackend
        backend = self.db.backend
        if type(backend) is SQLiteBackend:
            result._sqlite_relation = await backend._read_original_signal_outcome_relation(result, capture=True)
            if result._sqlite_relation is None:
                raise CustodyIntegrityError("original action result requires its plain native relation")
            table = 'main.visual_computer_actions'
        else:
            result._postgres_relation = await backend._capture_original_signal_outcome_relation(result)
            table = result._postgres_relation.qualified_name
        result._query = f"UPDATE {table} SET payload = ?, pending = 0 WHERE owner = ? AND session_key = ? AND action_id = ? AND payload = ? AND pending = 1"
        cast = "?" if type(backend) is SQLiteBackend else "CAST(? AS BYTEA)"
        result._match_query = f"SELECT 1 FROM {table} WHERE payload = ? AND owner = ? AND session_key = ? AND action_id = ? AND {cast} IS NOT NULL AND pending = 0"
        guard()

    @asynccontextmanager
    async def original_human_action_result(self, scope, session, request, *, guard):
        """Authenticate original action AND private lease/frame before input."""
        from datetime import UTC
        from .dispatch import _HUMAN_ORIGIN, _OriginalHumanDispatch
        from .human import HumanRecord
        from kestrel_sovereign.storage.original_human_action_result import (
            _AcceptedHumanActionResult, _OriginalHumanActionResult,
        )
        result = acceptance = None
        try:
            # The same existing owner lock serializes action/private/session
            # writers. It is released before native capture and driver IO.
            async with self._transaction(guard):
                owner, session_key = self._owner(scope), self._address("session", session.session_id)
                await self._lock_owner(owner)
                action = request.action
                if session.scope != scope or action.session_id != session.session_id:
                    raise ResourceConflict("original human result session differs")
                row = await self.db.fetchone("SELECT payload FROM visual_computer_actions WHERE owner = ? AND session_key = ? AND action_id = ?", (owner, session_key, action.action_id))
                parent = await self.db.fetchone("SELECT request_id, payload FROM visual_computer_requests WHERE owner = ? AND session_key = ?", (owner, session_key))
                key = self._address("private", session.session_id, "human", request.control_id)
                private = await self.db.fetchone("SELECT payload FROM visual_computer_private_records WHERE owner = ? AND record_key = ?", (owner, key))
                if row is None or parent is None or private is None:
                    raise ResourceNotFound("original human result custody absent")
                stored = self._open(owner, f"{session_key}:{action.action_id}", row[0], ActionRecord)
                custody = self._open(owner, parent[0], parent[1], CustodyRecord)
                human = self._open(owner, key, private[0], HumanRecord)
                origin = _HUMAN_ORIGIN.get()
                if (stored.channel != "human" or stored.control_id != request.control_id
                        or stored.request != action or stored.receipt is not None or stored.dispatch_started
                        or custody.session != session or custody.phase != "fenced" or not custody.human_private
                        or custody.human_control_id != request.control_id
                        or custody.human_control_epoch != session.control_epoch
                        or custody.pending_control is not None
                        or human.request is None or human.lease is None or human.frame is None
                        or human.revocation is not None or human.tombstone is not None
                        or type(origin) is not _OriginalHumanDispatch or not origin.active
                        or origin.trace is not None or origin.driver_entered
                        or origin.session != session or origin.request != request
                        or origin.lease != human.lease or origin.frame != human.frame):
                    raise ResourceConflict("original human result binding differs")
                consumer = self._address("human-consumer", scope.model_dump_json(), session.session_id, request.control_id)
                if request.consumer_id != consumer:
                    raise ResourceConflict("original human result consumer differs")
                human.lease.require_request(human.request)
                request.require_lease(human.lease, session, human.frame, at=datetime.now(UTC))
                acceptance = _AcceptedHumanActionResult(asyncio.current_task(), origin,
                    (owner, session_key, action.action_id), bytes(row[0]), stored.model_dump_json(),
                    origin.binding, (owner, key), bytes(private[0]))
                self._original_results[acceptance] = None
                result = _OriginalHumanActionResult(self, origin, owner, session_key, row[0], stored, admission=acceptance)
            await self._capture_original_action_relation(result, guard)
            yield result
        finally:
            if result is not None:
                result.close()
            elif acceptance is not None:
                self._original_results.pop(acceptance, None)

    def _open_action(self, owner, identity, payload, *, key=None):
        try:
            plain = AEADCipher(key or self._key).decrypt(bytes(payload), aad=f"{owner}:{identity}".encode())
            raw = json.loads(plain)
            if type(raw) is not dict: raise ValueError("invalid action payload")
        except (DecryptionError, ValueError, TypeError):
            raise CustodyIntegrityError("visual action custody verification failed") from None
        if raw.get("kind") == "visual-step-v1":
            try:
                record = PlanningRecord.model_validate(raw)
                if record.kind != "visual-step-v1" or record.state not in {"planning", "finished"} or (record.state == "planning" and record.answer is not None):
                    raise ValueError("invalid step phase")
                return record
            except (ValueError, TypeError):
                raise CustodyIntegrityError("invalid original visual step") from None
        return self._open(owner, identity, payload, ActionRecord, key=key)

    async def action(self, scope, session_id, action_id, *, accept=None, receipt=None, guard=None,
                     prepare=False, dispatch_revision=None, abandon_prepared=False, channel="agent", control_id=None,
                     _result_owner=None):
        async with self._transaction(guard, write=accept is not None or receipt is not None or dispatch_revision is not None or abandon_prepared):
            owner, session_key = self._owner(scope), self._address("session", session_id)
            if accept is not None or receipt is not None or dispatch_revision is not None or abandon_prepared:
                await self._lock_owner(owner)
            identity = f"{session_key}:{action_id}"
            row = await self.db.fetchone("SELECT payload FROM visual_computer_actions WHERE owner = ? AND session_key = ? AND action_id = ?", (owner, session_key, action_id))
            parent = await self.db.fetchone("SELECT released, retired FROM visual_computer_requests WHERE owner = ? AND session_key = ?", (owner, session_key))
            if (accept is not None or dispatch_revision is not None) and (parent is None or parent[0] or parent[1]):
                raise ResourceConflict("original action session is absent or physically released")
            if row is None:
                if accept is None:
                    raise ResourceNotFound("visual action not found")
                count = await self.db.fetchone("SELECT COUNT(*) FROM visual_computer_actions WHERE owner = ?", (owner,))
                if count[0] >= self.max_actions:
                    raise ResourceConflict("visual custody action capacity exhausted")
                stored = ActionRecord(request=accept, dispatch_started=not prepare, channel=channel, control_id=control_id)
                await self.db.execute("INSERT INTO visual_computer_actions (owner, session_key, action_id, payload) VALUES (?, ?, ?, ?)", (owner, session_key, action_id, self._seal(owner, identity, stored)))
            else:
                stored = self._open_action(owner, identity, row[0])
                if type(stored) is PlanningRecord:
                    if accept is not None or receipt is not None or dispatch_revision is not None or abandon_prepared or _result_owner is not None:
                        raise ResourceOutcomeUnknown("Original planning row is not an SDK action")
                    return stored
                if accept is not None and (stored.request != accept or stored.channel != channel or stored.control_id != control_id):
                    raise ResourceConflict("action ID already identifies different input")
            changed = False
            if dispatch_revision is not None:
                if stored.dispatch_started or stored.receipt is not None:
                    raise ResourceConflict("original action dispatch is no longer available")
                current = await self.db.fetchone("SELECT revision FROM visual_computer_requests WHERE owner = ? AND session_key = ?", (owner, session_key))
                if current is None or current[0] != dispatch_revision:
                    raise ResourceConflict("visual session changed before original dispatch")
                stored.dispatch_started, changed = True, True
            if abandon_prepared and not stored.dispatch_started and stored.receipt is None:
                request = stored.request
                stored.receipt = ActionReceipt(action_id=request.action_id, session_id=request.session_id,
                    observation_id=request.observation_id, control_epoch=request.control_epoch,
                    outcome="denied", recorded_at=datetime.now(request.not_after.tzinfo), reason_code="host_not_dispatched")
                changed = True
            if receipt is not None:
                if stored.receipt is not None and stored.receipt.outcome != "unknown" and stored.receipt != receipt:
                    raise ResourceConflict("accepted action receipt changed")
                stored.receipt, changed = receipt, True
            if changed:
                payload = self._seal(owner, identity, stored)
                if _result_owner is not None:
                    if dispatch_revision is None or _result_owner._identity != (owner, session_key, action_id):
                        raise ResourceConflict("original result owner differs from dispatch row")
                    _result_owner.dispatch_payload(bytes(row[0]), payload, stored)
                await self.db.execute("UPDATE visual_computer_actions SET payload = ?, pending = ? WHERE owner = ? AND session_key = ? AND action_id = ?", (payload, int(stored.receipt is None or stored.receipt.outcome == "unknown"), owner, session_key, action_id))
            if changed and parent is not None and parent[0] and stored.receipt is not None and stored.receipt.outcome != "unknown":
                await self.db.execute("DELETE FROM visual_computer_actions WHERE owner = ? AND session_key = ? AND action_id = ? AND pending = 0", (owner, session_key, action_id))
            return stored

    async def _lock_owner(self, owner):
        await self.db.execute("INSERT INTO visual_computer_owners (owner, generation) VALUES (?, 0) ON CONFLICT (owner) DO NOTHING", (owner,))
        await self.db.execute("UPDATE visual_computer_owners SET generation = generation + 1 WHERE owner = ?", (owner,))

    async def has_pending_actions(self, scope, session_id, guard=None, *, _step_owner=None):
        async with self._transaction(guard, write=False):
            owner, session_key = self._owner(scope), self._address("session", session_id)
            rows = await self.db.fetchall("SELECT action_id, payload FROM visual_computer_actions WHERE owner = ? AND session_key = ?", (owner, session_key))
            for row in rows:
                record = self._open_action(owner, f"{session_key}:{row[0]}", row[1])
                if _step_owner is not None:
                    from .step import _OriginalVisualStep
                    if type(_step_owner) is not _OriginalVisualStep:
                        raise ResourceConflict("Original step owner required")
                    if _step_owner.own_pending(scope, session_id, row[0], row[1]):
                        continue
                if (record.pending() if type(record) is PlanningRecord else record.receipt is None or record.receipt.outcome == "unknown"):
                    return True
            return False

    async def records(self, scope):
        """Internal host lifecycle only; exact original owner, no public list API."""
        async with self._transaction(write=False):
            owner = self._owner(scope)
            rows = await self.db.fetchall("SELECT request_id, payload FROM visual_computer_requests r WHERE owner = ? AND ((released = 0 AND retired = 0) OR EXISTS (SELECT 1 FROM visual_computer_actions a WHERE a.owner = r.owner AND a.session_key = r.session_key AND a.pending = 1))", (owner,))
            return [self._open(owner, row[0], row[1], CustodyRecord) for row in rows]

    async def private_record(self, scope, session_id, kind, identity, model, *, accept=None, update=None, guard=None):
        """Bounded encrypted extension custody; identifiers confer no authority."""
        if kind == "human":
            from .human import HumanRecord
            if (model is not HumanRecord or (accept is not None and type(accept) is not HumanRecord)
                    or (update is not None and type(update) is not HumanRecord)):
                raise ResourceConflict("original human custody schema required")
        async with self._transaction(guard, write=accept is not None or update is not None):
            owner = self._owner(scope)
            key = self._address("private", session_id, kind, identity)
            if accept is not None or update is not None:
                await self._lock_owner(owner)
            session_key = self._address("session", session_id)
            parent = await self.db.fetchone("SELECT released FROM visual_computer_requests WHERE owner = ? AND session_key = ?", (owner, session_key))
            if (accept is not None or update is not None) and (parent is None or parent[0]):
                raise ResourceConflict("private custody session is absent or physically released")
            row = await self.db.fetchone("SELECT payload FROM visual_computer_private_records WHERE owner = ? AND record_key = ?", (owner, key))
            if row is None:
                if accept is None:
                    raise ResourceNotFound("private visual custody not found")
                count = await self.db.fetchone("SELECT COUNT(*) FROM visual_computer_private_records p WHERE owner = ? AND (session_key IS NULL OR NOT EXISTS (SELECT 1 FROM visual_computer_requests r WHERE r.owner = p.owner AND r.session_key = p.session_key AND r.released = 1) OR EXISTS (SELECT 1 FROM visual_computer_actions a WHERE a.owner = p.owner AND a.session_key = p.session_key AND a.pending = 1))", (owner,))
                if count[0] >= self.max_actions:
                    raise ResourceConflict("private visual custody capacity exhausted")
                payload = self._seal(owner, key, accept)
                projection = await self._private_session_projection(owner, key, payload)
                await self.db.execute("INSERT INTO visual_computer_private_records (owner, record_key, payload, session_key) VALUES (?, ?, ?, ?)", (owner, key, payload, projection))
                stored = accept
            else:
                stored = self._open(owner, key, row[0], model)
            if update is not None:
                if kind == "human":
                    # Check the freshly decrypted row under the SAME native
                    # owner lock/transaction. A captured snapshot grants no
                    # right to discard terminal facts committed meanwhile.
                    HumanRecord._require_successor(update, stored)
                await self.db.execute("UPDATE visual_computer_private_records SET payload = ? WHERE owner = ? AND record_key = ?", (self._seal(owner, key, update), owner, key))
                return update
            return stored
