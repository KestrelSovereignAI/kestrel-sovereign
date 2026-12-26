"""Custody of the Docker resources the visual product fixture builds and runs.

The fixture builds through ``DockerBoundary``. That boundary runs the docker CLI
with an empty ``--config``, so buildx is not found and the daemon's legacy
builder runs the build. Measured on Docker Desktop 29.10.2 (Engine API 1.57)
on 2026-12-26:

* Killing the build client (SIGKILL, as ``DockerBoundary`` does on timeout)
  during a ``RUN`` step cancels the build. The daemon removes that step's
  container, and nothing is tagged.
* Steps that had already committed remain as untagged, unlabelled images. No
  tagged image descends from them.
* Without ``--force-rm``, a failing ``RUN`` leaves its container behind; with
  ``--force-rm``, the daemon removes it. Committed steps remain as above.
* After a completed build, removing the run's tag also removes the final
  image's untagged intermediate parents.
* ``docker image ls -a --filter label=...`` still lists a labelled image after
  it has lost its tag. Without ``-a``, the listing hides it.

So the fixture does three things:

* It builds with ``--force-rm``.
* It finds its final image and containers by the run's label, listing with
  ``-a``, whether or not the image is still tagged. An image ID would only be
  recorded after the build succeeds.
* It records the untagged images that appeared while its build ran, but never
  removes them. They are build cache: the same Dockerfile steps any build of it
  produces, so nothing proves they belong to this run alone. Removing images
  by ID is not done here, because its behaviour with shared references and
  retags is unproven. Any such image leaves cleanup unconfirmed, so an
  operator must check it with ``docker image history <id>`` before removing it.
"""

import json

from kestrel_sdk.resources import ResourceNotFound


def build_arguments(label, identity, tag, context):
    """The fixture's build command: labelled, uniquely tagged, never leaving a failed step's container."""
    return ["build", "--force-rm", "--label", f"{label}.proof={identity}", "--tag", tag, str(context)]


async def _ids(boundary, arguments):
    return frozenset((await boundary.invoke(arguments)).decode().split())


async def _all_images(boundary, *filters):
    return await _ids(boundary, ["image", "ls", "-aq", "--no-trunc", *filters])


async def _image(boundary, reference):
    try:
        return json.loads(await boundary.invoke(["image", "inspect", reference]))[0]
    except ResourceNotFound:
        return None


class BuildWindow:
    """The images that existed before the build, and those that existed once it completed."""

    def __init__(self, before):
        self.before = before
        self.after = None

    @classmethod
    async def open(cls, boundary):
        return cls(await _all_images(boundary))

    async def close(self, boundary):
        """Mark the build complete: later images are not the build's."""
        self.after = await _all_images(boundary)

    async def created(self, boundary):
        """Images that appeared during the build.

        For an unfinished build the window runs to now, because the daemon may
        still commit a step after the client is gone.
        """
        end = self.after if self.after is not None else await _all_images(boundary)
        return end - self.before


async def retire_fixture_resources(boundary, *, label, identity, tag, custody, window):
    """Remove this run's containers and image, and record anything left that cannot be removed.

    ``window`` is ``None`` when the build never started. The return value is
    true only when nothing this run created remains. A container or an image
    that carries the run's tag or label but fails the ownership checks is
    refused, not removed.
    """
    proof_key = f"{label}.proof"
    proof = f"label={proof_key}={identity}"
    owned = set(await _all_images(boundary, "--filter", proof))
    custody["owned_images_found"] = sorted(owned)

    containers = set(await _ids(boundary, ["ps", "-aq", "--no-trunc", "--filter", proof]))
    for image in sorted(owned):
        containers |= await _ids(boundary, ["ps", "-aq", "--no-trunc", "--filter", "ancestor=" + image])
    for container in sorted(containers):
        try:
            record = await boundary.inspect(container)
        except ResourceNotFound:
            continue
        if record["Image"] not in owned or (record["Config"].get("Labels") or {}).get(proof_key) != identity:
            raise RuntimeError(f"refusing to remove container {container[:12]}: not proven this run's")
        custody["forced_cleanup_containers"].append(record["Id"])
        await boundary.invoke(["container", "rm", "--force", record["Id"]])

    image = await _image(boundary, tag)
    if image is not None:
        if (image.get("Config", {}).get("Labels") or {}).get(proof_key) != identity:
            raise RuntimeError("refusing image cleanup: the run's tag names an image without the run's label")
        if custody.get("image_id") is None:
            custody["image_id"] = image["Id"]
        elif image["Id"] != custody["image_id"]:
            raise RuntimeError("refusing image cleanup: the run's tag names a different image")
        await boundary.invoke(["image", "rm", tag])

    left = set(await _all_images(boundary, "--filter", proof))
    custody["owned_images_left"] = sorted(left)
    custody["owned_containers_left"] = sorted(await _ids(boundary, ["ps", "-aq", "--no-trunc", "--filter", proof]))

    orphans = {}
    if window is not None:
        for candidate in sorted(await window.created(boundary) - left):
            inspected = await _image(boundary, candidate)
            if inspected is None or inspected.get("RepoTags"):
                continue
            history = (await boundary.invoke(["image", "history", "--no-trunc", "--format", "{{.CreatedBy}}",
                                              candidate])).decode().splitlines()
            orphans[candidate] = history[0] if history else ""
    custody["build_orphan_candidates"] = orphans
    return not (custody["owned_images_left"] or custody["owned_containers_left"] or orphans)
