#!/usr/bin/env python3
"""Opt-in real local SDK adapter/browser acceptance, using only owned resources."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
from pathlib import Path
import secrets
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

from kestrel_sdk.computer_use import (
    ActionRequest,
    ControlRequest,
    EnvironmentRequest,
    SessionRequest,
    TypeText,
)
from kestrel_sdk.resources import (
    ResourceConflict,
    ResourceNotFound,
    ResourceOutcomeUnknown,
    ResourceScope,
    ResourceUnsupported,
)
from kestrel_sovereign.execution_custody import execution_cleanup_debts
from kestrel_sovereign.visual_computer.docker import (
    DockerCommandError,
    DockerComputerDriver,
    DockerEnvironmentProvider,
    LABEL,
    PROFILE,
    PROVIDER,
)
from scripts.verify_visual_browser_sandbox import CONTEXT, source_identity
from scripts.visual_build_custody import (
    BuildWindow,
    build_arguments,
    image_store,
    retire_fixture_resources,
)
from scripts.visual_conformance_capture import (
    ConformanceCapture,
    proves_owned_container,
)
from scripts.visual_owned_peers import OwnedNetworkPeers


class AcceptanceCheckFailed(AssertionError):
    """A claim a real-Docker acceptance run exists to prove did not hold.

    The message names the claim.
    """


def require(holds, claim):
    """Fail the run unless ``holds``. The visual verifiers check with this, never ``assert``.

    ``python -O`` and ``PYTHONOPTIMIZE`` remove every ``assert`` statement,
    the expression it tests included. An awaited call inside the check then
    never runs either, so a run would report success having checked nothing
    and skipped steps such as an export's release.
    """
    if not holds:
        raise AcceptanceCheckFailed(claim)


@contextlib.contextmanager
def _kept(errors):
    """Keep a failure for the verdict rather than raising or dropping it.

    Used where a failure must neither replace one already in flight nor stop
    the steps after it. ``_settle`` raises every kept failure.
    """
    try:
        yield
    except Exception as error:  # noqa: BLE001 - re-raised with every other failure by _settle, never swallowed
        errors.append(error)


async def _attempt(step, errors):
    """Run one finalization step, keeping its failure for the verdict."""
    with _kept(errors):
        await step()


def _outcome_unknown(error):
    """Whether a body failure can leave an effect that cleanup cannot see.

    A Docker call that reported an unknown outcome can still land after
    cleanup, and so can one in flight when the run was interrupted
    (cancellation, Ctrl-C, interpreter exit) at a point it cannot know. The
    boundary reaps an interrupted call's CLI and then raises the caller's own
    cancellation, so such a call surfaces as the interruption itself. A CLI
    the boundary could not reap is recorded as a retirement debt on the error,
    whatever its type, and can still act after cleanup.
    """
    if execution_cleanup_debts(error):
        return True
    if not isinstance(error, Exception):
        return True
    if isinstance(error, ExceptionGroup):
        return error.subgroup(ResourceOutcomeUnknown) is not None
    return isinstance(error, ResourceOutcomeUnknown)


def _record_before_removal(record, resource):
    """Write the custody that names what a removal will remove, or refuse the removal.

    A removal cannot be undone, and custody is the only record of what it
    removed. A resource that custody cannot name is left in place, which
    fails cleanup.
    """
    try:
        record()
    except OSError as error:
        raise RuntimeError(
            f"owned {resource} left in place: custody could not name it before removal"
        ) from error


async def _join_task(task, primary):
    """Cancel and join a body task that may still own a Docker CLI process.

    A body failure can leave such a task running. Joining it before cleanup
    keeps every Docker operation ahead of the final snapshot. Cancelled, the
    boundary reaps the task's CLI and the task ends cancelled, which is not a
    failure. Any other failure of its own is reported unless it already is the
    primary failure. An interruption of this join is not survived; see
    ``_finalize``.
    """
    if task is None:
        return
    if not task.done():
        task.cancel()
    await asyncio.wait({task})
    if task.cancelled():
        return
    failure = task.exception()
    if failure is None or failure is primary:
        return
    if isinstance(failure, Exception):
        raise failure
    # Anything else (a BaseExceptionGroup, say) is the ended task's result, not
    # an interruption of the join. Raised as it is, it would abandon the
    # cleanup after it.
    raise RuntimeError(
        f"body call ended with {type(failure).__qualname__}"
    ) from failure


async def _close_peers(peers):
    """Confirm the owned network fixture is gone, closing it if the run did not."""
    if peers is not None and not peers.state["cleanup_confirmed"]:
        await peers.close()


async def _clean_up(
    errors, *, holding, primary, peers, release_container, remove_image
):
    """Clean up everything the run may own, keeping each step's failure in ``errors``.

    Each step proves ownership itself, so one failing never stops another. A
    body call still running is joined first, so no Docker operation outlives
    cleanup; the network peers go before the image their containers use.
    """
    await _attempt(lambda: _join_task(holding, primary), errors)
    await _attempt(lambda: _close_peers(peers), errors)
    await _attempt(release_container, errors)
    await _attempt(remove_image, errors)


def _describe(error):
    if error is None:
        return None
    cause = error.__cause__
    return {
        "type": type(error).__qualname__,
        "message": str(error),
        "cause": None if cause is None else type(cause).__qualname__,
    }


def _settle(primary, failures, passed):
    """Raise every failure together: none hides the primary one, and the primary hides none."""
    if passed:
        return
    if primary is None:
        if not failures:
            raise RuntimeError("adapter acceptance reached no verdict")
        if len(failures) == 1:
            raise failures[0]
        raise ExceptionGroup("adapter acceptance cleanup or capture failed", failures)
    if not failures:
        return  # The primary failure propagates unchanged.
    if isinstance(primary, Exception):
        raise ExceptionGroup(
            "adapter acceptance failed, and its cleanup or capture failed too",
            [primary, *failures],
        )
    # Cancellation and interpreter exit keep their own type; the rest stay attached.
    for error in failures:
        primary.add_note(
            f"finalization also failed: {type(error).__qualname__}: {error}"
        )


async def _finalize(
    *,
    boundary,
    custody,
    record,
    recorder,
    primary,
    uncertain,
    cleanup,
    persistence_errors,
):
    """Clean up owned resources, take the final daemon snapshot, then write final custody.

    Custody stays ``provisional`` until every Docker operation is over, and the
    final snapshot is the last of them. A run passes only when its body
    produced a result, custody is certain, every cleanup step was confirmed,
    every custody and diagnostics write succeeded (``persistence_errors``
    holds those the run already kept) and, with capture, the evidence is
    complete for one unchanged daemon.

    An interruption during finalization is not survived: ``_attempt`` keeps
    only ``Exception``, so a cancellation abandons the remaining cleanup steps
    and the final snapshot, and custody stays ``provisional``.
    """
    cleanup_errors = []
    await cleanup(cleanup_errors)
    custody["cleanup_confirmed"] = not uncertain and not cleanup_errors
    with _kept(persistence_errors):
        record()
    capture_errors = []
    if recorder is not None:
        await _attempt(
            lambda: recorder.capture_daemon(boundary.invoke, "final"), capture_errors
        )
        outstanding = recorder.outstanding_error([primary, *capture_errors])
        if outstanding is not None:
            capture_errors.append(outstanding)
        if not recorder.daemon_unchanged():
            # Cleanup's not-found replies prove nothing unless they came from
            # the daemon that held this run's resources.
            custody["cleanup_confirmed"] = False
        custody["conformance_capture"] = recorder.summary()
    passed = (
        primary is None
        and "result" in custody
        and custody["cleanup_confirmed"]
        and not capture_errors
        and not persistence_errors
    )
    custody.update(
        custody_state="final",
        outcome="passed" if passed else "failed",
        failures={
            "primary": _describe(primary),
            "cleanup": [_describe(error) for error in cleanup_errors],
            "capture": [_describe(error) for error in capture_errors],
            "persistence": [_describe(error) for error in persistence_errors],
        },
    )
    with _kept(persistence_errors):
        record()  # Its own failure cannot be in what it writes; _settle raises it.
    _settle(
        primary,
        [*cleanup_errors, *capture_errors, *persistence_errors],
        passed and not persistence_errors,
    )


async def run(output, socket, *, scenario=None, capture=False):
    if capture and scenario is not None:
        # A scenario owns its own adapters; capture could not see their inspections.
        raise ValueError("conformance capture covers only the adapter acceptance run")
    from kestrel_sovereign.visual_computer.docker import DockerBoundary, _identity

    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    # Refusals that need no Docker operation come before any custody exists, so
    # every custody record this run writes is one _finalize can make final.
    boundary = DockerBoundary(socket)
    identity = uuid4().hex
    scope = ResourceScope(tenant_id="synthetic", principal_id="adapter-proof")
    # The deterministic container the provider creates for this run's request.
    owner = _identity(scope, identity)
    owned_name = "kestrel-visual-" + owner
    tag = "kestrel-visual-adapter-proof:" + identity
    # Provisional until _finalize writes the verdict after the last Docker operation.
    custody = {
        "custody_state": "provisional",
        "outcome": None,
        "identity": identity,
        "image_tag": tag,
        "image_id": None,
        "lease": None,
        "cleanup_confirmed": False,
        "source": source_identity(),
        "scope": "local SDK Docker adapter",
    }

    def record():
        (output / "custody.json").write_text(json.dumps(custody, indent=2) + "\n")

    record()
    provider, lease, request, recorder = None, None, None, None
    holding, peers, primary, window = None, None, None, None
    uncertain = False
    # Custody and diagnostics writes that failed where raising would hide or
    # replace another failure; _finalize reports them and fails the run.
    persistence_errors = []

    async def release_container():
        if provider is not None and lease is not None:
            _record_before_removal(record, "container")
            released = await provider.release(lease.scope, lease)
            custody["lease"] = released.model_dump(mode="json")
            # The release is done and confirmed: a failure to record it is a
            # persistence failure, not a cleanup one.
            with _kept(persistence_errors):
                record()
        elif provider is not None and request is not None:
            # An unknown or refused acquire can still have created the
            # deterministic container. Remove it only on proof that it is ours.
            try:
                owned = await boundary.inspect(owned_name)
            except ResourceNotFound:
                return
            if not proves_owned_container(
                owned, label=LABEL, owner=owner, name=owned_name
            ):
                raise RuntimeError("refusing cleanup of unowned container")
            custody["unknown_container_id"] = owned["Id"]
            _record_before_removal(record, "container")
            await boundary.invoke(["container", "rm", "--force", owned["Id"]])
            try:
                await boundary.inspect(owned["Id"])
            except ResourceNotFound:
                return
            raise RuntimeError("owned container cleanup unconfirmed")

    async def remove_image():
        """Retire the run's image and its build's leftovers.

        ``scripts/visual_build_custody.py`` removes the image the run's tag
        names once it carries the run's label, prunes only parents that
        appeared during the build, and records the rest. Images built from the
        run's image carry its label too, so this proves the run built the image
        only on an isolated daemon (see that module's docstring). Custody is
        written before each removal, once it names what that removal will
        remove.
        Containers are removed only by the steps that made them (the release,
        the network peers and a scenario's own servers), whose proofs are
        stronger than the label a container copies from its image: one still
        on the image is refused, and it and the image are left.
        """
        confirmed = await retire_fixture_resources(
            boundary,
            label=LABEL,
            identity=identity,
            tag=tag,
            custody=custody,
            window=window,
            before_removal=lambda resource: _record_before_removal(record, resource),
            force_containers=False,
        )
        if not confirmed:
            raise RuntimeError("owned image cleanup unconfirmed; see custody.json")

    async def cleanup(errors):
        await _clean_up(
            errors,
            holding=holding,
            primary=primary,
            peers=peers,
            release_container=release_container,
            remove_image=remove_image,
        )

    try:
        if capture:
            recorder = ConformanceCapture(
                output / "conformance", label=LABEL, owner=owner, name=owned_name
            )
            await recorder.capture_daemon(boundary.invoke, "start")
            recorder.attach(boundary, "verifier")
        # Each result names the image store it was measured on (rv-4674-1).
        custody["image_store"] = await image_store(boundary)
        record()
        window = await BuildWindow.open(boundary)
        # Written ahead, so a hard kill, whose cleanup never runs, still leaves
        # what tells this build's images apart from those before it.
        (output / "images-before-build.private.txt").write_text(
            "".join(image_id + "\n" for image_id in sorted(window.before))
        )
        try:
            build = await boundary.invoke(
                build_arguments(LABEL, identity, tag, CONTEXT), timeout=600
            )
        except DockerCommandError as error:
            # A failed diagnostics write must not replace the unknown outcome.
            with _kept(persistence_errors):
                (output / "build.log").write_bytes(error.diagnostics.get_secret_value())
            raise
        await window.close(boundary)
        (output / "build.log").write_bytes(build)
        image = json.loads(await boundary.invoke(["image", "inspect", tag]))[0]
        # Once the build returns, its tag may already name another client's
        # image, so custody names the image only if it carries the run's
        # label. That is all the label proves: an image built FROM the run's
        # image carries it too, which is one reason the daemon must be
        # isolated (see scripts/visual_build_custody.py).
        if image["Config"].get("Labels", {}).get(LABEL + ".proof") != identity:
            raise RuntimeError("image ownership mismatch")
        custody["image_id"] = image["Id"]
        record()
        if scenario is not None:
            custody["result"] = await scenario(boundary, image, identity, output)
            if source_identity() != custody["source"]:
                raise RuntimeError("source changed during real Docker acceptance")
            custody["source_unchanged"] = True
            record()
            return custody
        provider = DockerEnvironmentProvider(
            docker_socket=socket,
            image="local-worker@" + image["Id"],
            credential_key=secrets.token_bytes(32),
        )
        if recorder is not None:
            recorder.attach(provider.boundary, "provider")
        now = datetime.now(UTC)
        request = EnvironmentRequest(
            request_id=identity,
            scope=scope,
            provider_id=PROVIDER,
            profile_id=PROFILE,
            image=provider.image,
            surface="browser",
            required_capabilities=frozenset(
                {"screenshot", "type", "key", "click", "takeover", "files"}
            ),
            location="local",
            requested_at=now,
            expires_at=now + timedelta(seconds=90),
            idle_ttl_seconds=80,
            ready_timeout_seconds=25,
            max_hourly_cost_usd=Decimal(0),
            max_total_cost_usd=Decimal(0),
        )
        quote = await provider.quote(request)
        lease = await provider.acquire(request, quote)
        custody["lease"] = lease.model_dump(mode="json")
        record()
        if recorder is not None:
            recorder.require_intact()
        repeated = await provider.acquire(request, quote)
        require(
            repeated.provider_resource_id == lease.provider_resource_id,
            "a repeated acquire returns the lease's own container",
        )
        connection = await provider.connect(scope, lease)
        require(
            connection == await provider.connect(scope, lease),
            "connecting twice to one lease returns the same connection",
        )
        driver = DockerComputerDriver(docker_socket=socket)
        if recorder is not None:
            recorder.attach(driver.boundary, "driver")
        session_request = SessionRequest(
            session_id="session-" + identity,
            scope=scope,
            lease_id=lease.lease_id,
            surface="browser",
            required_capabilities=request.required_capabilities,
            expires_at=lease.expires_at,
        )
        session = await driver.open(session_request, connection)
        require(
            (await provider.inspect(scope, lease)).state == "ready",
            "the provider reports the lease ready once a session is open",
        )
        admission = await driver._admission(connection)
        observation = await driver.observe(session)
        before = observation.image.get_secret_value()

        async def act(effect):
            observation = await driver.observe(session)
            action = ActionRequest(
                action_id=uuid4().hex,
                session_id=session.session_id,
                observation_id=observation.frame.observation_id,
                control_epoch=session.control_epoch,
                not_after=datetime.now(UTC) + timedelta(seconds=5),
                action=effect,
            )
            receipt = await driver.act(session, action)
            require(receipt.outcome == "completed", "each action completes")
            return action, receipt

        from kestrel_sdk.computer_use import Click

        await act(Click(x=20, y=20))
        typed, receipt = await act(TypeText(text="Persistent SDK browser draft"))
        require(
            await driver.act(session, typed) == receipt,
            "repeating an action returns its first receipt",
        )
        require(
            await driver.action_status(session, typed.action_id) == receipt,
            "action status returns the action's receipt",
        )
        after = (await driver.observe(session)).image.get_secret_value()
        require(before != after, "typing changed the browser's pixels")
        (output / "browser.png").write_bytes(after)
        # A separately constructed driver binds the same connection/page. It
        # cannot initialize a second browser or discard deduplication state.
        reconnect = DockerComputerDriver(docker_socket=socket)
        if recorder is not None:
            recorder.attach(reconnect.boundary, "reconnect-driver")
        require(
            await reconnect.open(session_request, connection) == session,
            "a second driver binds the same session",
        )
        require(
            await reconnect.action_status(session, typed.action_id) == receipt,
            "a second driver sees the first driver's receipt",
        )
        require(
            (await reconnect.observe(session)).image.get_secret_value() == after,
            "a second driver observes the same pixels",
        )
        from kestrel_sdk.artifacts import ArtifactRef, ArtifactFile, ArtifactManifest
        from kestrel_sdk.workspaces import (
            TransferLimits,
            WorkspaceExportRequest,
            WorkspaceImportRequest,
        )
        from pydantic import SecretBytes

        limits = TransferLimits(
            max_files=4, max_file_bytes=128 * 1024, max_total_bytes=256 * 1024
        )
        session = await driver.control(
            session,
            ControlRequest(
                request_id="workspace-pause",
                session_id=session.session_id,
                expected_control_epoch=session.control_epoch,
                operation="pause",
            ),
        )
        transfer = driver.workspace_transfer()

        def export_request(
            transfer_id, workspace_id="browser", paths=("document.html",)
        ):
            return WorkspaceExportRequest(
                transfer_id=transfer_id,
                session_id=session.session_id,
                lease_id=session.lease_id,
                control_epoch=session.control_epoch,
                workspace_id=workspace_id,
                expires_at=session.expires_at,
                limits=limits,
                paths=paths,
                entrypoint=paths[0],
            )

        frozen_request = export_request("browser-export")
        snapshot = await transfer.prepare_export(session, frozen_request)
        document = (
            await transfer.read_export(session, snapshot.snapshot_id, "document.html")
        ).get_secret_value()
        require(
            b"Persistent SDK browser draft" in document,
            "the exported document holds the typed draft",
        )
        require(
            await transfer.prepare_export(session, frozen_request) == snapshot,
            "preparing the same export again returns the same snapshot",
        )
        (output / "document.html").write_bytes(document)
        changed = document.replace(
            b"Persistent SDK browser draft", b"Pinned revision materialized in Docker"
        )
        file = ArtifactFile(
            path="nested/document.html",
            sha256=hashlib.sha256(changed).hexdigest(),
            size_bytes=len(changed),
            media_type="text/html",
        )
        incoming = WorkspaceImportRequest(
            transfer_id="materialize",
            session_id=session.session_id,
            lease_id=session.lease_id,
            control_epoch=session.control_epoch,
            workspace_id="fresh-revision",
            expires_at=session.expires_at,
            limits=limits,
            source=ArtifactRef(
                artifact_id="synthetic-artifact", revision_id="synthetic-revision"
            ),
            manifest=ArtifactManifest(files=(file,), entrypoint=file.path),
        )
        require(
            (await transfer.prepare_import(session, incoming)).state == "ready",
            "the import is prepared ready",
        )
        await transfer.write_import_file(
            session, incoming.transfer_id, file, SecretBytes(changed)
        )
        materialized = await transfer.commit_import(session, incoming.transfer_id)
        require(
            await transfer.commit_import(session, incoming.transfer_id) == materialized,
            "committing the import again returns the same materialization",
        )
        require(
            (await transfer.prepare_import(session, incoming)).materialization
            == materialized,
            "preparing a committed import returns its materialization",
        )
        exported = await transfer.prepare_export(
            session, export_request("revision-export", "fresh-revision", (file.path,))
        )
        require(
            (
                await transfer.read_export(session, exported.snapshot_id, file.path)
            ).get_secret_value()
            == changed,
            "the materialized revision exports byte for byte",
        )
        require(
            (await transfer.release_export(session, "revision-export")).state
            == "released",
            "the revision export is released",
        )
        # Exercise real symlink, hardlink and FIFO boundaries in this exact
        # uniquely owned container; no host filesystem is mounted or addressed.
        cid = lease.provider_resource_id
        adversarial = hashlib.sha256(b"adversarial").hexdigest()
        rejected = []
        for kind in ("symlink", "hardlink", "fifo"):
            await boundary.invoke(
                [
                    "exec",
                    cid,
                    "python",
                    "-c",
                    "from pathlib import Path; import os; "
                    "root=Path('/tmp/kestrel-browser/workspace-transfer/workspaces/"
                    + adversarial
                    + "'); "
                    "root.mkdir(exist_ok=True); p=root/'bad.txt'; p.unlink(missing_ok=True); "
                    "outside=Path('/tmp/adapter-proof-outside'); outside.write_bytes(b'PRIVATE FIXTURE'); "
                    + (
                        "p.symlink_to(outside)"
                        if kind == "symlink"
                        else "os.link(outside,p)"
                        if kind == "hardlink"
                        else "os.mkfifo(p)"
                    ),
                ]
            )
            test_request = export_request("reject-" + kind, "adversarial", ("bad.txt",))
            try:
                await transfer.prepare_export(session, test_request)
            except (ResourceUnsupported, ResourceOutcomeUnknown):
                rejected.append(kind)
            else:
                raise AssertionError("unsupported filesystem object exported")
            require(
                (await transfer.release_export(session, test_request.transfer_id)).state
                == "released",
                "a refused export is released",
            )
        require(
            rejected == ["symlink", "hardlink", "fifo"],
            "symlinks, hardlinks and FIFOs are each refused for export",
        )
        # Cleanup a partial import; no completion receipt can exist for it.
        pending = incoming.model_copy(
            update={"transfer_id": "partial", "workspace_id": "partial-target"}
        )
        await transfer.prepare_import(session, pending)
        require(
            (await transfer.abort_import(session, pending.transfer_id)).state
            == "aborted",
            "a partial import aborts",
        )
        try:
            await transfer.prepare_import(session, pending)
        except ResourceNotFound:
            pass
        else:
            raise AssertionError("aborted transfer was allocated again")
        # A racing empty destination cannot be overwritten by atomic commit.
        racing = incoming.model_copy(
            update={"transfer_id": "racing", "workspace_id": "racing-target"}
        )
        await transfer.prepare_import(session, racing)
        await transfer.write_import_file(
            session, racing.transfer_id, file, SecretBytes(changed)
        )
        racing_key = hashlib.sha256(b"racing-target").hexdigest()
        await boundary.invoke(
            [
                "exec",
                cid,
                "python",
                "-c",
                "from pathlib import Path; Path('/tmp/kestrel-browser/workspace-transfer/workspaces/"
                + racing_key
                + "').mkdir()",
            ]
        )
        try:
            await transfer.commit_import(session, racing.transfer_id)
        except ResourceConflict:
            pass
        else:
            raise AssertionError("atomic import replaced a racing destination")
        require(
            (await transfer.abort_import(session, racing.transfer_id)).state
            == "aborted",
            "the refused racing import aborts",
        )
        session = await driver.control(
            session,
            ControlRequest(
                request_id="workspace-resume",
                session_id=session.session_id,
                expected_control_epoch=session.control_epoch,
                operation="resume",
            ),
        )
        # Occupy all normal slots at the real in-container Unix socket.
        cid = lease.provider_resource_id
        holding = asyncio.create_task(
            boundary.invoke(
                [
                    "exec",
                    cid,
                    "python",
                    "-c",
                    "import socket,time; from pathlib import Path; "
                    "s=[socket.socket(socket.AF_UNIX) for _ in range(4)]; "
                    "[c.connect('/tmp/kestrel-browser/worker.sock') for c in s]; "
                    "Path('/tmp/adapter-proof-slots').touch(); time.sleep(8)",
                ]
            )
        )
        await boundary.invoke(
            [
                "exec",
                cid,
                "python",
                "-c",
                "import time; from pathlib import Path; p=Path('/tmp/adapter-proof-slots'); "
                "\nfor _ in range(100):\n if p.exists(): break\n time.sleep(.02)\nelse: raise SystemExit(1)",
            ]
        )
        try:
            await driver.observe(session)
        except ResourceOutcomeUnknown:
            pass
        else:
            raise AssertionError("normal slots were not occupied")
        started = asyncio.get_running_loop().time()
        taken = await driver.control(
            session,
            ControlRequest(
                request_id="takeover",
                session_id=session.session_id,
                expected_control_epoch=session.control_epoch,
                operation="takeover",
            ),
        )
        control_seconds = asyncio.get_running_loop().time() - started
        require(
            taken.controller == "human"
            and taken.state == "paused"
            and taken.control_epoch == session.control_epoch + 1,
            "takeover hands control to the human, paused, at the next epoch",
        )
        require(
            control_seconds < 5,
            "takeover completes within 5 seconds while every normal slot is held",
        )
        require(
            await driver.status(scope, session.session_id) == taken,
            "session status reports the takeover",
        )
        await holding
        try:
            await transfer.read_export(taken, snapshot.snapshot_id, "document.html")
        except ResourceConflict:
            pass
        else:
            raise AssertionError("takeover did not fence workspace reads")
        require(
            (await transfer.release_export(session, snapshot.snapshot_id)).state
            == "released",
            "the workspace snapshot is released after takeover",
        )
        try:
            await driver.act(session, typed)
        except ResourceConflict:
            pass
        else:
            raise AssertionError("stale control accepted")
        # Both destinations are inspected listeners owned by this proof. A
        # separate contained peer proves actual IPv4/IPv6 reachability first.
        # Cleanup closes the peers if this does not: a failure before this
        # close stays the primary one, and a failed close here fails the run
        # and is retried by cleanup, whose own failure leaves cleanup
        # unconfirmed.
        peers = OwnedNetworkPeers(
            boundary.invoke,
            image["Id"],
            identity,
            output / "owned-network",
            image_label=LABEL + ".proof",
        )
        await peers.start()
        refused = await peers.refuse_from(cid)
        await peers.close()
        # Exercise Linux-only atomic rename and lost receipt reconciliation
        # directly against the same image's production filesystem transport.
        linux_filesystem = json.loads(
            await boundary.invoke(
                [
                    "exec",
                    cid,
                    "python",
                    "-c",
                    r"""
import hashlib,json,secrets,sys
sys.path.insert(0,'/opt/kestrel-browser')
from pathlib import Path
from datetime import UTC,datetime,timedelta
from controller import BrowserController
from workspace import WorkspaceTransport
from kestrel_sdk.artifacts import ArtifactFile,ArtifactManifest,ArtifactRef
from kestrel_sdk.workspaces import TransferLimits,WorkspaceImportRequest
from kestrel_sdk.resources import ResourceConflict
def require(holds,claim):
 if not holds:raise AssertionError(claim)
request={"schema_version":1,"session_id":"filesystem-proof","scope":{"schema_version":1,"tenant_id":"synthetic","principal_id":"filesystem-proof","agent_id":None},"lease_id":"filesystem-proof","surface":"browser","required_capabilities":["screenshot"],"expires_at":(datetime.now(UTC)+timedelta(seconds=30)).isoformat()}
controller=BrowserController(object(),request)
controller._session.update(state="paused",controller="none",control_epoch=1)
session=dict(controller._session)
transport=WorkspaceTransport(controller,Path('/tmp/filesystem-proof-'+secrets.token_hex(8)))
content=b'VERIFIED REVISION'
file=ArtifactFile(path="draft.txt",sha256=hashlib.sha256(content).hexdigest(),size_bytes=len(content),media_type="text/plain")
def incoming(name):
 return WorkspaceImportRequest(transfer_id=name,session_id=session['session_id'],lease_id=session['lease_id'],control_epoch=1,workspace_id=name,expires_at=datetime.now(UTC)+timedelta(seconds=20),limits=TransferLimits(max_files=2,max_file_bytes=1024,max_total_bytes=2048),source=ArtifactRef(artifact_id="artifact",revision_id="revision"),manifest=ArtifactManifest(files=(file,),entrypoint=file.path))
racing=incoming('racing')
transport.prepare_import(session,racing)
transport.write_import_file(session,'racing',file,content)
destination=transport._area('workspaces','racing');destination.mkdir();inode=destination.stat().st_ino
try:transport.commit_import(session,'racing')
except ResourceConflict:pass
else:raise AssertionError('atomic install replaced a racing target')
require(destination.stat().st_ino==inode and list(destination.iterdir())==[],'the racing target is untouched and empty')
require(transport.abort_import(session,'racing').state=='aborted','the racing import aborts')
lost=incoming('lost-receipt')
transport.prepare_import(session,lost);transport.write_import_file(session,lost.transfer_id,file,content)
original=transport._persist
failed=[False]
def persist(record):
 if record['status'].state=='complete' and not failed[0]:
  failed[0]=True
  raise OSError('injected receipt fsync failure')
 return original(record)
transport._persist=persist
try:transport.commit_import(session,lost.transfer_id)
except OSError:pass
else:raise AssertionError('receipt persistence failure was hidden')
require(transport.records[lost.transfer_id]['status'].state=='unknown','a failed receipt write leaves the transfer unknown')
installed=transport._area('workspaces',lost.workspace_id);inode=installed.stat().st_ino
status=transport.status(session,lost.transfer_id)
require(status.state=='complete','status reconciles the installed workspace as complete')
require(transport.commit_import(session,lost.transfer_id)==status.materialization,'committing again returns the reconciled materialization')
require(installed.stat().st_ino==inode,'reconciliation installed no second copy')
require(transport._file(installed,file.path,1024)==content,'the installed file holds the imported content')
print(json.dumps({'racing_empty_target_not_replaced':True,'lost_receipt_reconciled_without_second_install':True}))
""",
                ]
            )
        )
        # No close: fixed lease expiry must terminate the actual PID tree.
        deadline = asyncio.get_running_loop().time() + 100
        while asyncio.get_running_loop().time() < deadline:
            state = (await boundary.inspect(cid))["State"]
            if not state["Running"]:
                break
            await asyncio.sleep(0.5)
        else:
            raise AssertionError("worker failed autonomous expiry")
        require(
            state["ExitCode"] == 0 and not state["OOMKilled"],
            "the worker exited cleanly on expiry, not OOM-killed",
        )
        require(
            datetime.fromisoformat(state["FinishedAt"]) >= lease.expires_at,
            "the worker stopped no earlier than the lease's expiry",
        )
        after_source = source_identity()
        if after_source != custody["source"]:
            raise RuntimeError("source changed during real Docker acceptance")
        custody["source_unchanged"] = True
        custody["result"] = {
            "workspace_snapshot": snapshot.model_dump(mode="json"),
            "materialization": materialized.model_dump(mode="json"),
            "filesystem_refusals": rejected,
            "linux_filesystem": linux_filesystem,
            "partial_import_aborted": True,
            "racing_target_not_replaced": True,
            "takeover_fenced_workspace_data": True,
            "persistent_pixels": True,
            "deduplicated_action": receipt.model_dump(mode="json"),
            "priority_takeover_seconds": control_seconds,
            "stale_control_refused": True,
            "refused_destinations": refused,
            "autonomous_expiry": state,
            "image_id": image["Id"],
            "image_architecture": image["Architecture"],
            "docker_version": json.loads(
                await boundary.invoke(["version", "--format", "{{json .}}"])
            ),
            "sandbox_admission": admission,
            "png_sha256": hashlib.sha256(after).hexdigest(),
        }
        record()
    except BaseException as error:
        primary = error  # Re-raised unchanged unless finalization adds failures; see _settle.
        if _outcome_unknown(error):
            # An unknown effect can still land, so cleanup cannot be confirmed.
            # Marked before any write, so no write failure can hide it.
            uncertain = True
            custody["outcome_unknown"] = True
            if isinstance(error, DockerCommandError):
                with _kept(persistence_errors):
                    (output / "operation.private.log").write_bytes(
                        error.diagnostics.get_secret_value()
                    )
            with _kept(persistence_errors):
                record()
        raise
    finally:
        await _finalize(
            boundary=boundary,
            custody=custody,
            record=record,
            recorder=recorder,
            primary=primary,
            uncertain=uncertain,
            cleanup=cleanup,
            persistence_errors=persistence_errors,
        )
    return custody


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--docker-socket", required=True)
    parser.add_argument(
        "--conformance-capture",
        action="store_true",
        help="Also retain raw explicit-socket daemon facts and every inspection of the owned "
        "container made through the verifier's attached boundaries, for review; this admits "
        "nothing",
    )
    args = parser.parse_args()
    result = asyncio.run(
        run(args.output.resolve(), args.docker_socket, capture=args.conformance_capture)
    )
    summary = {
        "passed": result["outcome"] == "passed",
        "cleanup_confirmed": result["cleanup_confirmed"],
        "evidence": str(args.output),
    }
    if args.conformance_capture:
        summary["conformance_capture_complete"] = result["conformance_capture"][
            "complete"
        ]
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
