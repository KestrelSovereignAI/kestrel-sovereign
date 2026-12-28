"""Custody of the Docker resources a real-Docker visual run builds and runs.

Two runs use it: the visual product fixture
(``tests/integration/visual_product_run.py``) and the adapters verifier
(``scripts/verify_visual_docker_adapters.py``). Each builds through
``DockerBoundary``. That boundary runs the docker CLI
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
* The daemon uses the containerd image store. ``image inspect`` reports
  ``RepoTags: []`` for a build intermediate. A base image pulled by
  ``name:tag@digest`` during the build keeps ``name:tag@digest`` in its
  ``RepoTags``. On the classic store (measured 2026-12-27) the same pull
  leaves ``RepoTags: []`` and only ``RepoDigests``, and ``image rm`` stops
  pruning at it all the same: a digest is a reference too.
* ``image rm <tag>`` prunes the image's untagged parents. When the build
  reused a cached step that predated the run, that older image was deleted
  too. With ``--no-cache`` the build reused nothing, the older image
  survived, and only the run's own steps were pruned.
* ``image inspect`` gives each build image's ``Parent``. ``image rm <tag>``
  prints ``Untagged: <tag>`` and then one ``Deleted: <id>`` line for the image
  and for each parent it pruned, stopping at the tagged base image.

Measured on fresh 29.10.2 daemons on 2026-12-27 (kestrel-sovereign#4674):

* On the classic image store (overlay2), ``image rm <tag>`` also prints a
  ``Deleted:`` line for each layer it frees: five lines for three images.
  On the containerd store the lines name exactly the images removed.
* On both stores, the images that leave ``image ls -aq`` across the removal
  are exactly the images it removed.
* On the classic store too, removing the tag pruned a cached parent that
  predated the build.

Measured on fresh 29.10.2 daemons on 2026-12-28, on both stores
(kestrel-sovereign#4670):

* When the run's tag has moved to an image that keeps another tag, removing
  it deletes nothing and leaves the run's image, with no tag, digest or
  child. When the tag has moved to an image with no other tag, that image is
  deleted.
* When the run's image carries another tag, removing the run's tag deletes
  nothing, and the run's image keeps that tag.
* When an image was built ``FROM`` the run's image, the classic store deletes
  nothing and keeps the run's image. The containerd store also keeps it, and
  ``image inspect`` still finds it, although it prints ``Deleted:`` for it;
  it deletes the image's parent step. On both, the child names the run's
  image as its ``Parent``.
* On the containerd store, ``image ls -aq`` prints an image once per tag, so
  a listing must be read as a set.

Nothing observes when a legacy build ends once its client is gone. A step or
the tag could land after any snapshot this module takes. A build whose end was
not observed is therefore never confirmed clean, whatever the snapshots show.

So a run that uses this module does these things:

* It builds with ``--force-rm --no-cache``.
* It finds the images and containers that carry the run's label, listing
  with ``-a``, whether or not the image is still tagged. An image ID would only be
  recorded after the build succeeds.
* After the removal, it records each untagged image that appeared during the
  build and is still there. If an unfinished build tagged its final image,
  removing that tag prunes the parents that appeared since the build started;
  any other untagged image could only be removed by ID. Removing images by ID
  is not done here, because its behaviour with shared references and retags
  is unproven. Any such image leaves cleanup unconfirmed, so an operator must
  check it with ``docker image history <id>`` before removing it.
* It records, but does not remove, images that arrived during the build
  with a tag or a digest. These are the base image it pulled, or another
  client's images. Confirmed cleanup means nothing this run *built* remains.
  A pulled base is an input, and on the required disposable daemon it goes
  with the daemon.

* Before it removes the image through its tag, it proves that every
  unreferenced parent the removal could prune appeared during the run's
  build. If any parent fails that proof, it removes the image with
  ``--no-prune`` and leaves cleanup unconfirmed.
* It lists every image immediately before and immediately after the
  removal, and checks that the images that disappeared are exactly the ones
  it proved: the image the tag names, carrying the run's label, and the
  parents that appeared during the build (ruling rv-4674-1). It does not read the
  ``Deleted:`` lines for this: on the classic store they also name layers. An
  image removed beyond the proof, or a proven one left behind, is recorded
  and raised, and nothing is repaired. This catches the tag moving, between
  the inspection and the removal, to an image whose last tag it was and on
  which no image depends: Docker then deletes that image. A tag moved to an image that keeps another tag
  deletes nothing; the run's own image then stays and is refused as left
  behind.
* When a removal deletes nothing while the run's tag goes and its image
  stays, it is refused naming what the daemon shows (ruling rv-4670-1): the
  image's other references and the images whose ``Parent`` it is, either of
  which can keep it. With neither, the observation is called consistent with
  the tag having moved to another image, which lost it; with either, the move
  is listed as possible only. Nothing is repaired.

  The checks have three known limits. Another client deleting its own image
  between the two listings looks like a deletion beyond the run, a false
  refusal. An image deleted and recreated with the same ID between them is
  not seen. A moved tag is reported, but the run does not name the image
  that lost it. The ownership inspection is the run's last read of the tag
  before the removal; the tag can move at any time after it, before the
  first listing included, and the removal takes it from wherever it then
  points. ``image rm`` prints that by the tag alone (``Untagged: <tag>``),
  and the listings record image IDs, which losing a tag does not change
  (#4670). The daemon's event stream does record it: the ``untag`` event
  carries the ID of the image the tag left, on both stores (#4759); the run
  does not read events. Reading the tag again before the removal would
  narrow the window, not close it. A Docker API that removes a tag only
  while it still names a given image would prevent the loss outright.
* Before each removal, once custody names what it will remove, it calls the
  run's ``before_removal``, which writes custody down. A removal cannot be
  undone, so one that custody could not name is not made.
* A container still on an image carrying the run's label is forced out only
  when the run says so (``force_containers``): the product fixture does, for containers its
  host left; the adapters verifier, whose own steps prove ownership more
  strongly, does not, and refuses any such container instead.

Labels prove less than they appear to. Docker copies an image's labels into
every container run from it, and into every image built ``FROM`` it. So a
container, or a derived image, that another client creates from the run's
image passes the label checks. If such an image takes the run's tag before
the run inspects the tag, it is recorded and removed as the run's image, and
cleanup can be confirmed. That, and the tag race above, are why both
runs require an isolated, disposable daemon that no other client changes
during the run.

What a run's custody records from this module (``custody.json`` for the
adapters verifier, which is not a private file):

* ``image_store``: the storage driver and the snapshotter the daemon reports,
  and nothing else about its storage.
* ``owned_images_found``, ``owned_images_left`` and ``owned_containers_left``:
  by full ID, every image and container carrying the run's label. As above,
  these can include ones another client made from the run's image.
* ``cleanup_refusals``, naming each refused container by the first 12
  characters of its ID; ``forced_cleanup_containers``, by full ID, when the run
  forces.
* ``image_id`` once the label proves it, ``prunable_parents``,
  ``unproven_parents``, and ``image_removal``: the command, Docker's report,
  the images removed and proven, and, for a removal that deleted nothing
  after which the tag is gone and the run's image remains, ``kept``: that
  image's other references and the images built from it.
* ``referenced_images_arrived_during_build``: images that appeared during the
  build with a tag or a digest, with those references; the pulled base, or
  another client's images.
* ``build_orphan_candidates``: untagged images that appeared during the build
  and remain, each with the step that created it (its ``CreatedBy`` text).
* ``build_end_observed``.

``referenced_images_arrived_during_build`` and ``build_orphan_candidates``
can name another client's images and their step text; on the required
isolated daemon there are none.
"""

import json

from kestrel_sdk.resources import ResourceNotFound


async def image_store(boundary):
    """Which image store the daemon uses: its storage driver, and the snapshotter it reports, if any.

    Recorded in the run's evidence, so each result names the image store it
    was measured on. The cleanup below is the same on every store. Measured on
    29.10.2: the containerd store reports ``driver-type`` in ``DriverStatus``
    (``io.containerd.snapshotter.v1``); the classic store reports none, which
    is kept as ``None``. A driver with no status at all (``vfs``) reports
    ``DriverStatus: null``. The rest of ``DriverStatus`` can name host
    filesystems and pools, and is not kept.
    """
    info = json.loads(await boundary.invoke(["info", "--format", "{{json .}}"]))
    status = dict(info["DriverStatus"] or ())
    return {"driver": info["Driver"], "driver_type": status.get("driver-type")}


def build_arguments(label, identity, tag, context):
    """The run's build command: labelled, uniquely tagged, never leaving a failed step's container."""
    return ["build", "--force-rm", "--no-cache", "--label", f"{label}.proof={identity}", "--tag", tag,
            str(context)]


async def _ids(boundary, arguments):
    return frozenset((await boundary.invoke(arguments)).decode().split())


async def _all_images(boundary, *filters):
    return await _ids(boundary, ["image", "ls", "-aq", "--no-trunc", *filters])


async def _image(boundary, reference):
    try:
        return json.loads(await boundary.invoke(["image", "inspect", reference]))[0]
    except ResourceNotFound:
        return None


def _referenced(image):
    """Whether a tag or a digest refers to ``image``: either stops ``image rm`` from pruning it."""
    return bool(image.get("RepoTags") or image.get("RepoDigests"))


async def _prunable_parents(boundary, image):
    """The unreferenced ancestors ``image rm`` may prune: the ``Parent`` chain up to the first referenced image."""
    chain, parent = [], image.get("Parent")
    while parent:
        ancestor = await _image(boundary, parent)
        if ancestor is None or _referenced(ancestor):
            break
        chain.append(parent)
        parent = ancestor.get("Parent")
    return chain


async def _remove_through_tag(boundary, *, tag, image, window, custody, refusals, before_removal):
    """Remove the tagged image through its tag, pruning only parents that appeared during the build."""
    parents = await _prunable_parents(boundary, image)
    built = await window.created(boundary) if window is not None else frozenset()
    unproven = [parent for parent in parents if parent not in built]
    custody["prunable_parents"] = parents
    custody["unproven_parents"] = unproven
    removal = ["image", "rm", tag] if not unproven else ["image", "rm", "--no-prune", tag]
    proven = {image["Id"], *(() if unproven else parents)}
    before_removal("image")
    custody["image_removal"] = await remove_and_compare(boundary, removal, proven, refusals)


async def _explain_a_removal_that_deleted_nothing(boundary, *, tag, image_id, record, refusals):
    """Say what the daemon shows when the run's tag went and its image stayed (ruling rv-4670-1).

    Measured on both stores on 29.10.2 (#4670): removing the run's tag deletes
    nothing, and leaves the run's image, when the tag had moved to an image
    that keeps another tag, when the run's image carries another reference,
    and, on the classic store, when an image built from it depends on it. The
    last two leave evidence on the run's image (its references) or on the
    daemon (an image whose ``Parent`` it is); a moved tag leaves none there,
    only an ``untag`` event, which the run does not read (#4759). The
    refusal names whichever evidence it finds, read after the removal, as able
    to keep the image, and lists a move as possible; with neither, it calls the
    observation consistent with a move. It asserts no cause. Nothing is
    repaired.
    """
    if await _image(boundary, tag) is not None:
        return
    kept = await _image(boundary, image_id)
    if kept is None:
        return
    references = [*(kept.get("RepoTags") or ()), *(kept.get("RepoDigests") or ())]
    children = []
    for candidate in sorted(await _all_images(boundary)):
        inspected = await _image(boundary, candidate)
        if inspected is not None and inspected.get("Parent") == image_id:
            children.append(candidate)
    record["kept"] = {"references": references, "children": children}
    observed = f"the run's tag is gone, its image {image_id} is still present, and nothing was deleted"
    moved = "the tag having moved to another image, which lost it; that image cannot be named (#4670)"
    causes = [*([f"other references {references}"] if references else ()),
              *([f"images built from it {children}"] if children else ())]
    if causes:
        refusals.append(f"{observed}: it has {' and '.join(causes)}, which can keep it; also possible: {moved}")
    else:
        refusals.append(f"{observed}: consistent with {moved}")


async def remove_and_compare(boundary, removal, proven, refusals):
    """Run ``removal`` and require the images it took to be exactly ``proven`` (rv-4674-1).

    Every image is listed immediately before and immediately after the
    removal; the printed ``Deleted:`` lines are kept as evidence only. An image
    removed beyond ``proven``, or one in it left behind, is appended to
    ``refusals``; nothing is repaired. Returns the record of the removal.
    """
    before = await _all_images(boundary)
    lines = (await boundary.invoke(removal)).decode().splitlines()
    removed = before - await _all_images(boundary)
    record = {
        "command": removal,
        "untagged": [line.removeprefix("Untagged: ") for line in lines if line.startswith("Untagged: ")],
        # As printed: evidence only. On the classic store these also name layers.
        "reported_deleted": [line.removeprefix("Deleted: ") for line in lines if line.startswith("Deleted: ")],
        "removed": sorted(removed),
        "proven": sorted(proven),
    }
    # A tag moved to another image shows here: Docker deletes that image when
    # the tag was its last.
    beyond = sorted(removed - proven)
    if beyond:
        refusals.append(f"the removal reached beyond the run: removed {beyond}")
    left = sorted(proven - removed)
    if left:
        refusals.append(f"the removal left images proven to be the run's: {left}")
    return record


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

        For an unfinished build the window runs to now. That catches only
        commits that landed before this scan, which is why an unfinished build
        is never confirmed.
        """
        end = self.after if self.after is not None else await _all_images(boundary)
        return end - self.before


async def retire_fixture_resources(boundary, *, label, identity, tag, custody, window, before_removal,
                                   force_containers):
    """Remove the containers and image carrying this run's label, and record anything left that cannot be removed.

    ``window`` is ``None`` when the build never started. The return value is
    true only when the build's end was observed and nothing this run built
    remains. A container or an image that carries the run's tag or label but
    fails the ownership checks is refused, not removed. Refusals are raised
    only after everything left has been recorded.

    ``before_removal`` is called with ``"container"`` or ``"image"`` before
    each removal, once ``custody`` names what it will remove: a removal cannot
    be undone, so a caller can write custody down first. If it raises, nothing
    more is removed and its error propagates.

    ``force_containers`` says whether a container still on an image carrying
    the run's label, and carrying the label itself, is removed by force. Docker copies an image's
    labels into every container run from it, so the label proves the
    container is the run's only on a daemon no other client uses. A run that
    removes its own containers through stronger proofs passes false: a
    container left on the image is then refused, and it and the image stay.
    ``custody["forced_cleanup_containers"]`` names each container that needed
    forcing, before its removal is tried. ``owned_containers_left`` then says
    whether it went, unless ``before_removal`` or the removal raised first:
    the error propagates and nothing after it is recorded.
    """
    proof_key = f"{label}.proof"
    proof = f"label={proof_key}={identity}"
    refusals = []
    # Filled in place, so a later Docker failure cannot lose a recorded refusal.
    custody["cleanup_refusals"] = refusals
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
            refusals.append(f"container {container[:12]}: not proven this run's")
            continue
        if not force_containers:
            refusals.append(f"container {container[:12]}: still on an image carrying the run's label; not forced")
            continue
        custody["forced_cleanup_containers"].append(record["Id"])
        before_removal("container")
        await boundary.invoke(["container", "rm", "--force", record["Id"]])

    image = await _image(boundary, tag)
    if image is not None:
        if (image.get("Config", {}).get("Labels") or {}).get(proof_key) != identity:
            refusals.append("the run's tag names an image without the run's label")
        elif custody.get("image_id") not in (None, image["Id"]):
            refusals.append("the run's tag names a different image")
        else:
            custody["image_id"] = image["Id"]
            # A refused container may still be using the image: leave both,
            # recorded below, rather than meet the daemon's conflict.
            if not refusals:
                await _remove_through_tag(boundary, tag=tag, image=image, window=window, custody=custody,
                                          refusals=refusals, before_removal=before_removal)

    left = set(await _all_images(boundary, "--filter", proof))
    custody["owned_images_left"] = sorted(left)
    custody["owned_containers_left"] = sorted(await _ids(boundary, ["ps", "-aq", "--no-trunc", "--filter", proof]))

    orphans, arrived = {}, {}
    if window is not None:
        for candidate in sorted(await window.created(boundary) - left):
            inspected = await _image(boundary, candidate)
            if inspected is None:
                continue
            if _referenced(inspected):
                arrived[candidate] = [*(inspected.get("RepoTags") or ()), *(inspected.get("RepoDigests") or ())]
                continue
            history = (await boundary.invoke(["image", "history", "--no-trunc", "--format", "{{.CreatedBy}}",
                                              candidate])).decode().splitlines()
            orphans[candidate] = history[0] if history else ""
    custody["build_orphan_candidates"] = orphans
    custody["referenced_images_arrived_during_build"] = arrived
    custody["build_end_observed"] = window is None or window.after is not None
    removal = custody.get("image_removal")
    if removal is not None and not removal["removed"]:
        # Last, once what was left is recorded: it inspects every image, and a
        # failure there must not lose that record.
        await _explain_a_removal_that_deleted_nothing(boundary, tag=tag, image_id=custody["image_id"],
                                                      record=removal, refusals=refusals)
    if refusals:
        raise RuntimeError("refusing cleanup: " + "; ".join(refusals))
    return custody["build_end_observed"] and not (
        custody["owned_images_left"] or custody["owned_containers_left"] or orphans
        or custody.get("unproven_parents"))


async def retire_keeping_primary_failure(boundary, *, primary_failed, custody, **arguments):
    """Retire the run's resources without letting a cleanup error replace the run's own failure.

    With no failure in flight, a cleanup error is raised as usual. While one
    is propagating (a failed step, an interrupt or a cancellation), a cleanup
    error is recorded in ``custody["cleanup_failure"]`` instead, cleanup stays
    unconfirmed, and the original keeps propagating. Raising here would
    replace it: an interrupt would no longer stop the session.
    """
    try:
        return await retire_fixture_resources(boundary, custody=custody, **arguments)
    except Exception as error:
        # Every cleanup error, recorded and not raised, only while another
        # failure propagates; ``custody["cleanup_failure"]`` names it.
        if not primary_failed:
            raise
        custody["cleanup_failure"] = {"type": type(error).__qualname__, "reason": str(error)[:300]}
        return False
