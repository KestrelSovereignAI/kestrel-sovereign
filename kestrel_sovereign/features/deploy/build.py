"""Docker image build/push port — replaces ``scripts/cloudrun/build.sh``.

Sub-PR 1.3 of epic #1050 (host-side bash → Python), brought under the
release contract by #4412 L2 (rv-4412-1 item 1, au-4412-1 C1/C3).

What a release build does
-------------------------

One image is built per target and pushed under ONE concrete tag. There is
no ``:latest`` co-tag, and ``latest`` and ``current`` are refused as tags.
The push goes through the backend's :class:`~.registry.ImageRegistry`,
which authenticates it and then reads back the digest the registry reports
for the tag. :attr:`BuildResult.image` carries that digest; a deploy pins it.

No credential enters a build: there is no BuildKit ``--secret``, no
``--ssh`` and no credential ``--build-arg``. Inputs a Dockerfile needs
from private sources are staged on the trusted runner first, by declared
pre-build hooks (``[[build.pre_build]]`` in ``deploy_config.toml``), and
reach the build as the named context :data:`PREBUILD_CONTEXT`. A hook's
command may name the build context it stages for with the
:data:`BUILD_CONTEXT_PLACEHOLDER` (#4412 L2b).

Public surface
--------------

* :data:`DEFAULT_TARGETS` — the two canonical images.
* :data:`PREBUILD_CONTEXT` — the named build context hooks stage into.
* :data:`BUILD_CONTEXT_PLACEHOLDER` — the one placeholder a hook command
  may hold.
* :class:`BuildTarget`, :class:`BuildResult`, :class:`BuildError`.
* :class:`PreBuildHook`, :func:`load_pre_build_hooks`.
* :func:`build_target` — build (and optionally push) one target.
* :func:`build_all` — iterate targets, raise on the first error (with
  the partial result list attached).

Independence from :class:`DeployManager`
----------------------------------------

The agent-tool surface (``DeployFeature.deploy_agent``) intentionally
does NOT expose builds — agents shouldn't be running ``docker buildx``.

Subprocess handling
-------------------

All subprocess invocations use the list form — no shell. The ``runner``
parameter is injectable so unit tests can mock without touching real
``docker``. It is called as ``runner(argv, *, env=None, input=None,
cwd=None)`` and returns an object with ``returncode``.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .contract import ImageDigestRef, require_release_tag
from .models import DeployManagerError

if TYPE_CHECKING:
    from .models import DeploymentProfile
    from .registry import ImageRegistry

logger = logging.getLogger(__name__)

#: The named build context pre-build hooks stage into. A Dockerfile reads
#: it with ``RUN --mount=type=bind,from=kestrel-prebuild,...`` or
#: ``COPY --from=kestrel-prebuild ...``.
PREBUILD_CONTEXT = "kestrel-prebuild"

#: The one placeholder a hook's ``command`` may hold. Every occurrence, in
#: any element, is replaced by the absolute path of the build context (the
#: project root ``docker build`` builds from). It is plain string
#: replacement: no other ``{`` or ``}`` may appear in a command element.
BUILD_CONTEXT_PLACEHOLDER = "{build_context}"

_DEFAULT_PLATFORMS = ("linux/amd64", "linux/arm64")
_HOOK_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
_HOOK_KEYS = frozenset({"name", "images", "command", "outputs"})
_BRACE_TOKEN = re.compile(r"\{[^{}]*\}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class BuildTarget:
    """One image we know how to build.

    Attributes:
        image_name: Short name for the image (without registry prefix or
            tag), e.g. ``"kestrel"`` or ``"kestrel-multi_agent"``. The
            backend's registry decides the repository it pushes to.
        dockerfile: Path to the Dockerfile, relative to the project
            root, e.g. ``Path("docker/Dockerfile.cloudrun")``.
        description: Human-readable label used in log lines.
    """

    image_name: str
    dockerfile: Path
    description: str


@dataclass
class BuildResult:
    """Outcome of one :func:`build_target` invocation.

    ``image_refs`` holds the one ``repository:tag`` reference the build
    wrote. ``image`` is the digest the registry reported for it after the
    push, or ``None`` for a local-only build. ``skipped_reason`` is set
    when a target was filtered out; a skipped target carries nothing else.
    """

    target: BuildTarget
    image_refs: List[str] = field(default_factory=list)
    pushed: bool = False
    image: Optional[ImageDigestRef] = None
    skipped_reason: Optional[str] = None
    duration_seconds: Optional[float] = None


class BuildError(Exception):
    """A build step failed: a pre-build hook, ``docker build``, the push,
    or the registry read-back.

    Holds the image ref, the step and (for a command) its exact argv so
    the operator can reproduce it without re-running the whole pipeline.
    """

    def __init__(
        self,
        image_ref: str,
        command: List[str],
        stderr: str = "",
        partial_results: Optional[List[BuildResult]] = None,
        *,
        step: str = "docker build",
    ) -> None:
        self.image_ref = image_ref
        self.command = command
        self.stderr = stderr
        self.step = step
        # ``partial_results`` is populated by :func:`build_all` so callers
        # can show ``built kestrel; failed kestrel-multi_agent`` rather
        # than throwing away the successful first build's diagnostics.
        self.partial_results: List[BuildResult] = partial_results or []
        cmd_str = f" from `{' '.join(command)}`" if command else ""
        suffix = f"\nstderr: {stderr}" if stderr else ""
        super().__init__(f"{step} failed for {image_ref}{cmd_str}{suffix}")


# ---------------------------------------------------------------------------
# Default targets
# ---------------------------------------------------------------------------

# The canonical image names. ``kestrel-multi_agent`` (underscore) is the
# name CI and the deploy profiles use; the hyphenated name of the retired
# bash scripts is not carried forward.
DEFAULT_TARGETS: List[BuildTarget] = [
    BuildTarget(
        image_name="kestrel",
        dockerfile=Path("docker/Dockerfile.cloudrun"),
        description="single-agent",
    ),
    BuildTarget(
        image_name="kestrel-multi_agent",
        dockerfile=Path("docker/Dockerfile.multi_agent"),
        description="multi_agent host",
    ),
]


# ---------------------------------------------------------------------------
# Pre-build hooks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreBuildHook:
    """A command run on the trusted runner before an image is built.

    The command runs, without a shell, in a fresh empty working directory
    with the runner's own environment and credentials. Only the
    ``outputs`` it declares (relative paths inside that directory) are
    passed on, as the named build context :data:`PREBUILD_CONTEXT`.
    Nothing else of the runner, its credentials included, reaches the build.

    ``command`` is kept as declared; :meth:`argv` gives the argv that runs,
    with :data:`BUILD_CONTEXT_PLACEHOLDER` replaced. The hook may read the
    build context it names that way. It must not write there: the build
    context is what ``docker build`` sends to the daemon, and the only path
    from the hook into the build is meant to be its declared outputs. That
    is a convention; nothing checks the build context around a hook yet
    (#4553).
    """

    name: str
    images: Tuple[str, ...]
    command: Tuple[str, ...]
    outputs: Tuple[str, ...]

    def argv(self, build_context: Path) -> List[str]:
        """``command`` with every :data:`BUILD_CONTEXT_PLACEHOLDER` replaced.

        ``build_context`` must be absolute: the hook runs in its own scratch
        directory, where a relative path would name somewhere else.
        """
        if not build_context.is_absolute():
            raise ValueError(f"build context {build_context} must be absolute")
        value = str(build_context)
        return [element.replace(BUILD_CONTEXT_PLACEHOLDER, value) for element in self.command]


def _hook_error(index: int, message: str) -> DeployManagerError:
    return DeployManagerError(f"[[build.pre_build]] entry {index + 1}: {message}")


def _string_list(index: int, entry: Mapping[str, Any], key: str) -> Tuple[str, ...]:
    value = entry.get(key)
    if not isinstance(value, list) or not value:
        raise _hook_error(index, f"{key} must be a non-empty list of strings")
    if not all(isinstance(item, str) and item for item in value):
        raise _hook_error(index, f"{key} must hold non-empty strings only")
    return tuple(value)


def _hook_command(index: int, entry: Mapping[str, Any]) -> Tuple[str, ...]:
    """The declared ``command``, refusing any brace but the placeholder.

    A mistyped placeholder would otherwise reach the hook as a literal
    string, so every ``{`` or ``}`` outside :data:`BUILD_CONTEXT_PLACEHOLDER`
    is refused by name. There is no escape for a literal brace.
    """
    command = _string_list(index, entry, "command")
    for position, element in enumerate(command):
        rest = element.replace(BUILD_CONTEXT_PLACEHOLDER, "")
        if "{" not in rest and "}" not in rest:
            continue
        token = _BRACE_TOKEN.search(rest)
        named = token.group(0) if token else ("{" if "{" in rest else "}")
        raise _hook_error(
            index,
            f"command element {position + 1} holds {named!r}; "
            f"{BUILD_CONTEXT_PLACEHOLDER} is the only placeholder and no other "
            "brace is allowed",
        )
    return command


def _output_path(index: int, output: str) -> PurePosixPath:
    if (
        output.startswith("/")
        or "\\" in output
        or any(part in ("", ".", "..") for part in output.split("/"))
    ):
        raise _hook_error(
            index,
            f"output {output!r} must be a relative path inside the hook's "
            "working directory, with no '.', '..' or empty parts",
        )
    return PurePosixPath(output)


def _overlaps(a: PurePosixPath, b: PurePosixPath) -> bool:
    return a == b or a in b.parents or b in a.parents


def load_pre_build_hooks(config: Optional[Mapping[str, Any]]) -> Tuple[PreBuildHook, ...]:
    """Read ``[[build.pre_build]]`` from a loaded ``deploy_config.toml``.

    Each entry has exactly ``name``, ``images`` (the image names it stages
    for), ``command`` (argv, run without a shell, that may hold
    :data:`BUILD_CONTEXT_PLACEHOLDER`) and ``outputs`` (relative paths the
    command creates). An unknown key, a duplicate name, a brace in
    ``command`` other than the placeholder, or two hooks of one image
    declaring overlapping outputs is refused by name.
    """
    build = (config or {}).get("build") or {}
    if not isinstance(build, Mapping):
        raise DeployManagerError("[build] in deploy_config.toml must be a table")
    entries = build.get("pre_build") or []
    if not isinstance(entries, list):
        raise DeployManagerError("[[build.pre_build]] must be an array of tables")
    hooks: List[PreBuildHook] = []
    claimed: Dict[str, List[Tuple[PurePosixPath, str]]] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise _hook_error(index, "must be a table")
        unknown = sorted(set(entry) - _HOOK_KEYS)
        if unknown:
            raise _hook_error(index, f"unknown keys {', '.join(unknown)}")
        name = entry.get("name")
        if not isinstance(name, str) or _HOOK_NAME.fullmatch(name) is None:
            raise _hook_error(index, "name must be lowercase letters, digits and hyphens")
        if any(hook.name == name for hook in hooks):
            raise _hook_error(index, f"name {name!r} is used by another hook")
        images = _string_list(index, entry, "images")
        command = _hook_command(index, entry)
        outputs = _string_list(index, entry, "outputs")
        paths = [_output_path(index, output) for output in outputs]
        for image in images:
            for path in paths:
                for other_path, other in claimed.get(image, []):
                    if _overlaps(path, other_path):
                        raise _hook_error(
                            index,
                            f"output {str(path)!r} overlaps {str(other_path)!r} that "
                            f"{other!r} stages for image {image!r}",
                        )
                claimed.setdefault(image, []).append((path, name))
        hooks.append(PreBuildHook(name=name, images=images, command=command, outputs=outputs))
    return tuple(hooks)


def _hook_failure(hook: PreBuildHook, argv: List[str], image_ref: str, message: str) -> BuildError:
    """A failed hook, carrying the argv that ran so it can be reproduced."""
    return BuildError(image_ref, argv, message, step=f"pre-build hook {hook.name!r}")


def _refuse_symlinked_parents(
    scratch: Path, hook: PreBuildHook, argv: List[str], output: str, image_ref: str
) -> None:
    """Refuse an output reached through a parent that is not a real directory.

    ``outputs = ["a/b"]`` with ``a`` a symlink would otherwise stage files
    from outside the hook's working directory.
    """
    for parent in reversed(PurePosixPath(output).parents[:-1]):
        path = scratch / parent
        if os.path.lexists(path) and not stat.S_ISDIR(path.lstat().st_mode):
            raise _hook_failure(
                hook,
                argv,
                image_ref,
                f"output {output!r} is reached through {parent}, "
                "which is not a regular file or directory",
            )


def _refuse_special_files(
    root: Path, hook: PreBuildHook, argv: List[str], output: str, image_ref: str
) -> None:
    """Refuse a symlink or special file at, or anywhere under, an output."""
    found = [root]
    if stat.S_ISDIR(root.lstat().st_mode):
        for parent, dirnames, filenames in os.walk(root):
            found.extend(Path(parent) / name for name in (*dirnames, *filenames))
    for path in found:
        mode = path.lstat().st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise _hook_failure(
                hook,
                argv,
                image_ref,
                f"output {output!r} contains {path.relative_to(root.parent)}, "
                "which is not a regular file or directory",
            )


def _stage_pre_build(
    hooks: Sequence[PreBuildHook],
    image_name: str,
    image_ref: str,
    *,
    build_context: Path,
    workdir: Path,
    runner: Callable[..., Any],
) -> Optional[Path]:
    """Run ``image_name``'s hooks and collect their outputs under ``workdir``.

    ``build_context`` (absolute) replaces :data:`BUILD_CONTEXT_PLACEHOLDER`
    in each command. Each hook still runs in its own empty directory under
    ``workdir``, and its outputs are read from there only.

    Returns the directory to pass as :data:`PREBUILD_CONTEXT`, or ``None``
    when no hook stages for this image.
    """
    selected = [hook for hook in hooks if image_name in hook.images]
    if not selected:
        return None
    context = workdir / "context"
    context.mkdir()
    for hook in selected:
        argv = hook.argv(build_context)
        scratch = Path(tempfile.mkdtemp(prefix=f"{hook.name}-", dir=workdir))
        logger.info("Running pre-build hook %s for %s", hook.name, image_name)
        logger.debug("Pre-build hook %s argv: %s", hook.name, argv)
        completed = runner(argv, cwd=str(scratch))
        if completed.returncode != 0:
            raise _hook_failure(hook, argv, image_ref, getattr(completed, "stderr", "") or "")
        for output in hook.outputs:
            _refuse_symlinked_parents(scratch, hook, argv, output, image_ref)
            produced = scratch / output
            if not os.path.lexists(produced):
                raise _hook_failure(
                    hook, argv, image_ref, f"it did not create its declared output {output!r}"
                )
            _refuse_special_files(produced, hook, argv, output, image_ref)
            destination = context / output
            destination.parent.mkdir(parents=True, exist_ok=True)
            if produced.is_dir():
                shutil.copytree(produced, destination)
            else:
                shutil.copy2(produced, destination)
    return context


def _reads_prebuild_context(dockerfile: Path) -> bool:
    try:
        text = dockerfile.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise DeployManagerError(f"Dockerfile {dockerfile} does not exist") from error
    return f"from={PREBUILD_CONTEXT}" in text


# ---------------------------------------------------------------------------
# Single-target build
# ---------------------------------------------------------------------------


def _default_runner(
    cmd: List[str],
    *,
    env: Optional[Dict[str, str]] = None,
    input: Optional[str] = None,
    cwd: Optional[str] = None,
) -> Any:
    """``subprocess.run`` with check=False and output streamed live.

    A non-zero exit is wrapped in :class:`BuildError` by the caller.
    Output is not captured: docker builds emit progress the operator
    wants to see, and buffering many minutes of it makes the CLI look
    hung. ``input`` (a registry token handed to ``docker login`` on
    stdin) is never logged.
    """
    import subprocess

    return subprocess.run(
        cmd,
        env=env,
        input=input,
        cwd=cwd,
        text=input is not None,
        check=False,
    )


def _build_command(
    target: BuildTarget,
    *,
    image_ref: str,
    platforms: Sequence[str],
    push: bool,
    multi_arch: bool,
    prebuild: Optional[Path],
    project_root: Path,
) -> List[str]:
    """The ``docker buildx build`` (or plain ``docker build``) argv.

    One ``-t``; no ``--secret``, ``--ssh`` or ``--build-arg``. Hook
    outputs arrive as the named context :data:`PREBUILD_CONTEXT`.
    """
    if multi_arch:
        cmd = ["docker", "buildx", "build", "--platform", ",".join(platforms)]
    else:
        cmd = ["docker", "build"]
    cmd.extend(["-f", str(project_root / target.dockerfile)])
    if prebuild is not None:
        cmd.extend(["--build-context", f"{PREBUILD_CONTEXT}={prebuild}"])
    cmd.extend(["-t", image_ref])
    if multi_arch:
        # Without --push or --load buildx leaves the result only in its
        # cache. ``--load`` writes it into the local daemon, which takes a
        # single platform only (checked by the caller).
        cmd.append("--push" if push else "--load")
    cmd.append(str(project_root))
    return cmd


def _run_step(
    runner: Callable[..., Any],
    cmd: List[str],
    image_ref: str,
    env: Optional[Dict[str, str]],
    step: str,
) -> None:
    completed = runner(cmd, env=env)
    if completed.returncode != 0:
        raise BuildError(image_ref, cmd, getattr(completed, "stderr", "") or "", step=step)


def build_target(
    target: BuildTarget,
    *,
    registry: "ImageRegistry",
    tag: str,
    profile: Optional["DeploymentProfile"] = None,
    platforms: Sequence[str] = _DEFAULT_PLATFORMS,
    push: bool = True,
    multi_arch: bool = True,
    pre_build_hooks: Sequence[PreBuildHook] = (),
    project_root: Optional[Path] = None,
    runner: Optional[Callable[..., Any]] = None,
) -> BuildResult:
    """Build (and optionally push) one image target.

    Args:
        target: The :class:`BuildTarget` describing what to build.
        registry: The backend registry the image pushes to. It names the
            repository, authenticates the push and reports the digest.
        tag: The concrete release tag (``latest``/``current`` refused).
        profile: The deploy profile scoping the registry, if any.
        platforms: Buildx platforms (multi-arch mode only).
        push: Push and read back the digest; False keeps the build local.
        multi_arch: ``docker buildx build`` when True, else plain
            ``docker build`` followed by ``docker push``.
        pre_build_hooks: Hooks from :func:`load_pre_build_hooks`; those
            naming this image run first.
        project_root: The build context; defaults to ``Path.cwd()``. Its
            absolute path replaces :data:`BUILD_CONTEXT_PLACEHOLDER` in
            hook commands.
        runner: Injectable replacement for :func:`subprocess.run`.

    Raises:
        BuildError: a hook, build, push or read-back step failed.
        DeployManagerError: the tag, registry, Dockerfile or hook
            declarations are invalid.
        ValueError: ``--load`` was asked for more than one platform.
    """
    tag = require_release_tag(tag)
    if project_root is None:
        project_root = Path.cwd()
    if runner is None:
        runner = _default_runner
    if multi_arch and not push and len(platforms) > 1:
        raise ValueError(
            "kestrel deploy build --no-push requires a single --platforms "
            f"value (got {list(platforms)}). buildx --load only supports "
            "single-platform builds. Pass e.g. --platforms linux/amd64 "
            "or drop --no-push to keep the multi-arch push path."
        )

    image_ref = f"{registry.image_repository(profile, target.image_name)}:{tag}"
    reads_prebuild = _reads_prebuild_context(project_root / target.dockerfile)
    staged = any(target.image_name in hook.images for hook in pre_build_hooks)
    if reads_prebuild and not staged:
        raise DeployManagerError(
            f"{target.dockerfile} reads the {PREBUILD_CONTEXT!r} build context, but no "
            f"[[build.pre_build]] hook stages files for image {target.image_name!r}"
        )
    if staged and not reads_prebuild:
        raise DeployManagerError(
            f"[[build.pre_build]] stages files for image {target.image_name!r}, but "
            f"{target.dockerfile} never reads the {PREBUILD_CONTEXT!r} build context"
        )
    env: Optional[Dict[str, str]] = None
    if not multi_arch:
        # Named contexts need BuildKit; force it on older docker installs.
        env = {**os.environ, "DOCKER_BUILDKIT": "1"}

    started = time.monotonic()
    image: Optional[ImageDigestRef] = None
    with tempfile.TemporaryDirectory(prefix="kestrel-prebuild-") as workdir:
        prebuild = _stage_pre_build(
            pre_build_hooks,
            target.image_name,
            image_ref,
            build_context=project_root.absolute(),
            workdir=Path(workdir),
            runner=runner,
        )

        def build_and_push(ref: str) -> None:
            cmd = _build_command(
                target,
                image_ref=ref,
                platforms=platforms,
                push=push,
                multi_arch=multi_arch,
                prebuild=prebuild,
                project_root=project_root,
            )
            _run_step(runner, cmd, ref, env, "docker build")
            if push and not multi_arch:
                _run_step(runner, ["docker", "push", ref], ref, env, "docker push")

        if push:
            try:
                image = registry.push_image(
                    profile,
                    target.image_name,
                    tag,
                    build_and_push,
                    runner=runner,
                    require_index=multi_arch and len(platforms) > 1,
                )
            except DeployManagerError as error:
                raise BuildError(image_ref, [], str(error), step="registry push") from error
        else:
            build_and_push(image_ref)

    return BuildResult(
        target=target,
        image_refs=[image_ref],
        pushed=push,
        image=image,
        duration_seconds=time.monotonic() - started,
    )


# ---------------------------------------------------------------------------
# Multi-target orchestrator
# ---------------------------------------------------------------------------


def build_all(
    *,
    registry: "ImageRegistry",
    tag: str,
    profile: Optional["DeploymentProfile"] = None,
    targets: Sequence[BuildTarget] = (),
    platforms: Sequence[str] = _DEFAULT_PLATFORMS,
    push: bool = True,
    multi_arch: bool = True,
    pre_build_hooks: Sequence[PreBuildHook] = (),
    project_root: Optional[Path] = None,
    runner: Optional[Callable[..., Any]] = None,
) -> List[BuildResult]:
    """Call :func:`build_target` for each of ``targets`` (default: all).

    The first failing target raises :class:`BuildError`, with the results
    of the targets already built attached as ``partial_results``.
    """
    if not targets:
        targets = DEFAULT_TARGETS

    results: List[BuildResult] = []
    for tgt in targets:
        try:
            result = build_target(
                tgt,
                registry=registry,
                tag=tag,
                profile=profile,
                platforms=platforms,
                push=push,
                multi_arch=multi_arch,
                pre_build_hooks=pre_build_hooks,
                project_root=project_root,
                runner=runner,
            )
        except BuildError as e:
            e.partial_results = list(results)
            raise
        results.append(result)

    return results


__all__ = [
    "BuildTarget",
    "BuildResult",
    "BuildError",
    "BUILD_CONTEXT_PLACEHOLDER",
    "DEFAULT_TARGETS",
    "PREBUILD_CONTEXT",
    "PreBuildHook",
    "load_pre_build_hooks",
    "build_target",
    "build_all",
]
