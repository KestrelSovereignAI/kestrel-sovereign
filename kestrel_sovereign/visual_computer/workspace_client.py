"""Shared typed workspace-transfer client for an authorized worker exchange."""

import base64
import hashlib

from pydantic import SecretBytes
from kestrel_sdk.resources import ResourceNotFound, ResourceOutcomeUnknown, ResourceUnsupported

from .docker import _record


def workspace_transfer_id(arguments):
    """Find the original transfer identity in one canonical SDK envelope."""
    if "request" in arguments:
        transfer_id = arguments["request"]["transfer_id"]
    else:
        transfer_id = arguments.get("snapshot_id", arguments.get("transfer_id"))
    if not isinstance(transfer_id, str) or not transfer_id:
        raise ResourceUnsupported("workspace_original_transfer_id_required")
    return transfer_id


class WorkspaceTransferClient:
    """Decode and bind receipts while the driver owns dispatch and authorization."""

    def __init__(self, exchange):
        self._call = exchange

    async def prepare_export(self, session, request):
        from kestrel_sdk.workspaces import WorkspaceSnapshot
        return _record(WorkspaceSnapshot, await self._call(session, "prepare_export", {"request": request.model_dump(mode="json")}))

    async def read_export(self, session, snapshot_id, path):
        status = await self.status(session, snapshot_id)
        if status is None or status.snapshot is None:
            raise ResourceNotFound("workspace_snapshot_unavailable")
        file = next((file for file in status.snapshot.manifest.files if file.path == path), None)
        if file is None:
            raise ResourceNotFound("workspace_file_not_selected")
        result = await self._call(session, "read_export", {"snapshot_id": snapshot_id, "path": path})
        try:
            content = base64.b64decode(result["content_base64"], validate=True)
            if len(content) != file.size_bytes or hashlib.sha256(content).hexdigest() != file.sha256:
                raise ValueError
            return SecretBytes(content)
        except (KeyError, ValueError, TypeError):
            raise ResourceOutcomeUnknown("workspace_snapshot_integrity_failure") from None

    async def release_export(self, session, transfer_id):
        from kestrel_sdk.workspaces import WorkspaceTransferStatus
        return _record(WorkspaceTransferStatus, await self._call(session, "release_export", {"transfer_id": transfer_id}))

    async def prepare_import(self, session, request):
        from kestrel_sdk.workspaces import WorkspaceTransferStatus
        return _record(WorkspaceTransferStatus, await self._call(session, "prepare_import", {"request": request.model_dump(mode="json")}))

    async def write_import_file(self, session, transfer_id, file, content):
        from kestrel_sdk.workspaces import WorkspaceTransferStatus
        value = content.get_secret_value()
        if len(value) > 128 * 1024 or len(value) != file.size_bytes or hashlib.sha256(value).hexdigest() != file.sha256:
            raise ResourceUnsupported("workspace_file_exceeds_transport_or_integrity_bounds")
        return _record(WorkspaceTransferStatus, await self._call(session, "write_import_file", {
            "transfer_id": transfer_id, "file": file.model_dump(mode="json"),
            "content_base64": base64.b64encode(value).decode()}))

    async def commit_import(self, session, transfer_id):
        from kestrel_sdk.workspaces import WorkspaceMaterialization
        return _record(WorkspaceMaterialization, await self._call(session, "commit_import", {"transfer_id": transfer_id}))

    async def abort_import(self, session, transfer_id):
        from kestrel_sdk.workspaces import WorkspaceTransferStatus
        return _record(WorkspaceTransferStatus, await self._call(session, "abort_import", {"transfer_id": transfer_id}))

    async def status(self, session, transfer_id):
        from kestrel_sdk.workspaces import WorkspaceTransferStatus
        result = await self._call(session, "status", {"transfer_id": transfer_id})
        return _record(WorkspaceTransferStatus, result) if result is not None else None
