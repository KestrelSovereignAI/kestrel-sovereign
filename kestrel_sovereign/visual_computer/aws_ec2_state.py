"""Private EC2 launch and retirement facts on the original visual lease row."""

from datetime import datetime
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator
from kestrel_sdk.resources import ResourceConflict

from .aws_ec2_launch import AwsEc2PilotWorker, PROVIDER


FLEET_ID = re.compile(r"fleet-[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", re.ASCII)
TEMPLATE_ID = re.compile(r"lt-[a-f0-9]{17}", re.ASCII)
Stage = Literal["template_pending", "template_declined", "template_ready",
                "fleet_pending", "fleet_declined", "fleet_ready", "worker_ready",
                "fleet_closing", "fleet_terminated", "fleet_closed", "template_closing", "retired"]
_NEXT = {
    "template_pending": {"template_ready", "template_declined"},
    "template_declined": {"retired"},
    "template_ready": {"fleet_pending", "template_closing"},
    "fleet_pending": {"fleet_ready", "fleet_declined"},
    "fleet_declined": {"template_closing"},
    "fleet_ready": {"worker_ready", "fleet_closing"},
    "worker_ready": {"fleet_closing"},
    "fleet_closing": {"fleet_terminated"},
    "fleet_terminated": {"fleet_closed"},
    "fleet_closed": {"template_closing"},
    "template_closing": {"retired"},
}


class AwsEc2FleetState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, revalidate_instances="always")

    lease_id: str
    account_id: str
    client_token: str
    deadline: datetime
    plan_sha256: str
    stage: Stage = "template_pending"
    template_id: str | None = None
    fleet_id: str | None = None
    worker: AwsEc2PilotWorker | None = None

    @model_validator(mode="after")
    def validate_identities(self):
        if (not self.lease_id or not re.fullmatch(r"[0-9]{12}", self.account_id) or self.deadline.utcoffset() is None
                or any(not re.fullmatch(r"[a-f0-9]{64}", value) for value in
                       (self.client_token, self.plan_sha256))
                or (self.stage != "retired" and
                    (self.stage in {"template_pending", "template_declined"}) != (self.template_id is None))
                or (self.template_id is not None and TEMPLATE_ID.fullmatch(self.template_id) is None)
                or (self.fleet_id is not None and (self.template_id is None or FLEET_ID.fullmatch(self.fleet_id) is None))):
            raise ValueError("invalid original EC2 Fleet identities")
        if (self.stage in {"fleet_ready", "worker_ready", "fleet_closing", "fleet_terminated", "fleet_closed"} and self.fleet_id is None
                or self.stage in {"template_pending", "template_declined", "template_ready",
                                  "fleet_pending", "fleet_declined"} and self.fleet_id is not None
                or self.stage == "worker_ready" and self.worker is None
                or self.worker is not None and (
                    self.worker.fleet_id != self.fleet_id or self.worker.deadline != self.deadline
                    or self.worker.client_token != self.client_token or self.worker.account_id != self.account_id)):
            raise ValueError("original EC2 Fleet stage differs from its resource identities")
        return self

    def require_record(self, record):
        lease = record.lease
        if (record.acquisition is not None or record.remote_environment is not None
                or record.request.digest() != self.client_token or record.quote is None
                or lease is None or lease.lease_id != self.lease_id or lease.quote_id != record.quote.quote_id
                or lease.request_id != record.request.request_id or lease.scope != record.request.scope
                or lease.provider_id != PROVIDER or lease.location != "remote" or lease.expires_at != self.deadline
                or self.deadline > record.request.expires_at
                or lease.provider_resource_id != (self.worker.instance_id if self.worker is not None else None)):
            raise ResourceConflict("original EC2 Fleet lease differs")
        if self.worker is not None:
            self.worker.require_original_lease(record.request, lease)
        if record.aws_ssm is not None and record.aws_ssm.worker != self.worker:
            raise ResourceConflict("original EC2 Fleet and SSM worker differ")
        if record.phase in {"leased", "opening", "active", "fenced"} and (self.worker is None or self.stage != "worker_ready"):
            raise ResourceConflict("ready EC2 custody requires its original worker")
        if record.phase == "released" and self.stage != "retired":
            raise ResourceConflict("release requires original Fleet and template retirement")

    def require_successor(self, previous, *, releasing):
        if previous is None:
            if releasing or self.stage != "template_pending":
                raise ResourceConflict("original EC2 launch must begin before dispatch")
            return
        if (self.lease_id != previous.lease_id or self.account_id != previous.account_id
                or self.client_token != previous.client_token
                or self.deadline != previous.deadline or self.plan_sha256 != previous.plan_sha256
                or self.stage not in _NEXT.get(previous.stage, ())
                or any(getattr(previous, name) is not None and getattr(self, name) != getattr(previous, name)
                       for name in ("template_id", "fleet_id", "worker"))):
            raise ResourceConflict("original EC2 Fleet transition differs")
        if self.stage not in {"template_ready", "fleet_ready"} and releasing != (
                self.stage in {"fleet_closing", "fleet_terminated", "fleet_closed", "template_closing", "retired"}):
            raise ResourceConflict("original EC2 Fleet transition differs from release intent")

    def advance(self, stage: Stage, **identities):
        return self.model_copy(update={"stage": stage, **identities})
