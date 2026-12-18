"""Tests for ``kestrel_sovereign.features.deploy.build``.

Sub-PR 1.3 of epic #1050 ported ``scripts/cloudrun/build.sh``; #4412 L2
brought the build under the release contract (rv-4412-1 item 1,
au-4412-1 C1/C3):

* one concrete tag, no ``:latest`` co-tag, aliases refused;
* the push goes through the backend's ``ImageRegistry`` and the result
  carries the digest the registry reports;
* no credential reaches the build (no ``--secret``/``--ssh``/
  ``--build-arg``); private inputs are staged by ``[[build.pre_build]]``
  hooks and reach the build as the ``kestrel-prebuild`` named context.

Docker is replaced by the injectable ``runner``; the registry by a fake
``ImageRegistry`` whose ``push_image`` is core's real implementation.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import patch

import pytest

from kestrel_sovereign.features.deploy.build import (
    DEFAULT_TARGETS,
    PREBUILD_CONTEXT,
    BuildError,
    BuildResult,
    PreBuildHook,
    _default_runner,
    build_all,
    build_target,
    load_pre_build_hooks,
)
from kestrel_sovereign.features.deploy.contract import ImageDigestRef, InexactIdentityError
from kestrel_sovereign.features.deploy.models import DeployManagerError
from kestrel_sovereign.features.deploy.registry import (
    ImageRegistry,
    RegistryCredentials,
    RegistryError,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DIGEST = "sha256:" + "a" * 64
TAG = "v1.2.3"
CREDENTIAL_FLAGS = ("--secret", "--ssh", "--build-arg")


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeRegistry(ImageRegistry):
    """A registry whose read-back is canned; ``push_image`` stays core's."""

    def __init__(self, root: str = "gcr.io/test-project", *, digest_error=None, auth_error=None):
        self.root = root
        self.events: List[tuple] = []
        self.digest_error = digest_error
        self.auth_error = auth_error

    def image_repository(self, profile, image_name):
        return f"{self.root}/{image_name}"

    def registry_credentials(self, profile, repository):
        return RegistryCredentials("user", "token")

    def authenticate_push(self, profile, repository, runner):
        self.events.append(("auth", repository))
        if self.auth_error is not None:
            raise self.auth_error

    def image_digest(self, profile, image_name, tag, *, require_index=False):
        self.events.append(("digest", image_name, tag, require_index))
        if self.digest_error is not None:
            raise self.digest_error
        return ImageDigestRef(self.image_repository(profile, image_name), DIGEST)


class Runner:
    """Records every command; a hook command (``cwd`` given) runs ``on_hook``."""

    def __init__(
        self,
        *,
        fail: Optional[Callable[[List[str]], bool]] = None,
        on_hook: Optional[Callable[[Path], None]] = None,
        on_build: Optional[Callable[[List[str]], None]] = None,
        registry: Optional[FakeRegistry] = None,
    ):
        self.calls: List[Dict[str, Any]] = []
        self.fail = fail
        self.on_hook = on_hook
        self.on_build = on_build
        self.registry = registry

    def __call__(self, cmd, *, env=None, input=None, cwd=None):
        self.calls.append({"cmd": list(cmd), "env": env, "input": input, "cwd": cwd})
        if self.registry is not None:
            self.registry.events.append(("run", cmd[:3]))
        if cwd is not None and self.on_hook is not None:
            self.on_hook(Path(cwd))
        if cmd[:2] == ["docker", "build"] or cmd[:3] == ["docker", "buildx", "build"]:
            if self.on_build is not None:
                self.on_build(cmd)
        failed = self.fail is not None and self.fail(cmd)
        return SimpleNamespace(returncode=1 if failed else 0, stderr="boom" if failed else "")

    def commands(self) -> List[List[str]]:
        return [call["cmd"] for call in self.calls]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A build context with both Dockerfiles; multi_agent reads the hook context."""
    docker = tmp_path / "docker"
    docker.mkdir()
    (docker / "Dockerfile.cloudrun").write_text("FROM scratch\n")
    (docker / "Dockerfile.multi_agent").write_text(
        "FROM scratch\n"
        f"RUN --mount=type=bind,from={PREBUILD_CONTEXT},source=wheels,target=/w true\n"
    )
    return tmp_path


SINGLE = DEFAULT_TARGETS[0]
MULTI = DEFAULT_TARGETS[1]
WHEEL_HOOK = PreBuildHook(
    name="github-app-wheel",
    images=("kestrel-multi_agent",),
    command=("make-wheel",),
    outputs=("wheels",),
)


def _make_wheels(cwd: Path) -> None:
    (cwd / "wheels").mkdir()
    (cwd / "wheels" / "pkg-1.0-py3-none-any.whl").write_text("wheel")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


def test_build_result_defaults():
    r = BuildResult(target=SINGLE)
    assert r.image_refs == []
    assert r.pushed is False
    assert r.image is None
    assert r.skipped_reason is None
    assert r.duration_seconds is None


def test_build_error_names_step_ref_command_and_stderr():
    cmd = ["docker", "buildx", "build", "."]
    err = BuildError("gcr.io/p/kestrel:v1", cmd, "boom", step="docker push")
    assert (err.image_ref, err.command, err.stderr, err.step) == (
        "gcr.io/p/kestrel:v1",
        cmd,
        "boom",
        "docker push",
    )
    assert str(err) == "docker push failed for gcr.io/p/kestrel:v1 from `docker buildx build .`\nstderr: boom"


def test_build_error_default_step_is_docker_build():
    assert BuildError("r", []).step == "docker build"
    assert str(BuildError("r", [])) == "docker build failed for r"


def test_default_targets_are_the_two_canonical_images():
    assert [(t.image_name, t.dockerfile) for t in DEFAULT_TARGETS] == [
        ("kestrel", Path("docker/Dockerfile.cloudrun")),
        ("kestrel-multi_agent", Path("docker/Dockerfile.multi_agent")),
    ]


# ---------------------------------------------------------------------------
# build_target: argv, push and digest read-back
# ---------------------------------------------------------------------------


def test_multi_arch_push_builds_one_tag_then_reads_back_the_index_digest(project):
    registry = FakeRegistry()
    runner = Runner(registry=registry)

    result = build_target(SINGLE, registry=registry, tag=TAG, project_root=project, runner=runner)

    assert runner.commands() == [
        [
            "docker", "buildx", "build",
            "--platform", "linux/amd64,linux/arm64",
            "-f", str(project / "docker/Dockerfile.cloudrun"),
            "-t", "gcr.io/test-project/kestrel:v1.2.3",
            "--push",
            str(project),
        ]
    ]
    # Authenticate, build+push, then read back: a two-platform push must
    # resolve to an image index (C1).
    assert registry.events == [
        ("auth", "gcr.io/test-project/kestrel"),
        ("run", ["docker", "buildx", "build"]),
        ("digest", "kestrel", TAG, True),
    ]
    assert result.image == ImageDigestRef("gcr.io/test-project/kestrel", DIGEST)
    assert result.image_refs == ["gcr.io/test-project/kestrel:v1.2.3"]
    assert result.pushed is True
    assert result.duration_seconds is not None


def test_no_credential_or_latest_co_tag_reaches_the_build(project):
    registry = FakeRegistry()
    runner_with_hook = Runner(on_hook=_make_wheels)
    build_target(MULTI, registry=registry, tag=TAG, project_root=project,
                 runner=runner_with_hook, pre_build_hooks=(WHEEL_HOOK,))
    for call in runner_with_hook.calls:
        cmd = call["cmd"]
        assert not any(flag in cmd for flag in CREDENTIAL_FLAGS), cmd
        assert not any(part.endswith(":latest") for part in cmd), cmd
        assert call["input"] is None
        if cmd[0] == "docker":
            assert cmd.count("-t") == 1


@pytest.mark.parametrize("tag", ["latest", "current", "", "LATEST", "bad tag"])
def test_alias_or_invalid_tag_is_refused_before_anything_runs(project, tag):
    registry = FakeRegistry()
    runner = Runner()
    with pytest.raises(InexactIdentityError):
        build_target(SINGLE, registry=registry, tag=tag, project_root=project, runner=runner)
    assert runner.calls == []
    assert registry.events == []


def test_single_platform_push_does_not_require_an_index(project):
    registry = FakeRegistry()
    build_target(SINGLE, registry=registry, tag=TAG, platforms=("linux/amd64",),
                 project_root=project, runner=Runner())
    assert registry.events[-1] == ("digest", "kestrel", TAG, False)


def test_no_push_loads_locally_and_reads_back_nothing(project):
    registry = FakeRegistry()
    runner = Runner()
    result = build_target(SINGLE, registry=registry, tag=TAG, platforms=("linux/amd64",),
                          push=False, project_root=project, runner=runner)
    assert runner.commands()[0][-2:] == ["--load", str(project)]
    assert "--push" not in runner.commands()[0]
    assert registry.events == []
    assert result.image is None
    assert result.pushed is False


def test_no_push_with_several_platforms_is_refused(project):
    with pytest.raises(ValueError, match="single --platforms"):
        build_target(SINGLE, registry=FakeRegistry(), tag=TAG, push=False,
                     project_root=project, runner=Runner())


def test_plain_docker_build_pushes_then_reads_back_a_manifest(project):
    registry = FakeRegistry()
    runner = Runner(registry=registry)
    result = build_target(SINGLE, registry=registry, tag=TAG, multi_arch=False,
                          project_root=project, runner=runner)
    ref = "gcr.io/test-project/kestrel:v1.2.3"
    assert runner.commands() == [
        ["docker", "build", "-f", str(project / "docker/Dockerfile.cloudrun"), "-t", ref,
         str(project)],
        ["docker", "push", ref],
    ]
    # Named build contexts need BuildKit; the plain path forces it on.
    assert all(call["env"]["DOCKER_BUILDKIT"] == "1" for call in runner.calls)
    assert registry.events[-1] == ("digest", "kestrel", TAG, False)
    assert result.image is not None


def test_plain_docker_build_without_push_skips_the_push(project):
    runner = Runner()
    build_target(SINGLE, registry=FakeRegistry(), tag=TAG, multi_arch=False, push=False,
                 project_root=project, runner=runner)
    assert [cmd[:2] for cmd in runner.commands()] == [["docker", "build"]]


def test_default_project_root_is_cwd(project, monkeypatch):
    monkeypatch.chdir(project)
    runner = Runner()
    build_target(SINGLE, registry=FakeRegistry(), tag=TAG, project_root=None, runner=runner)
    assert runner.commands()[0][-1] == str(project)


def test_build_failure_raises_and_reads_back_nothing(project):
    registry = FakeRegistry()
    runner = Runner(fail=lambda cmd: "build" in cmd)
    with pytest.raises(BuildError) as exc:
        build_target(SINGLE, registry=registry, tag=TAG, project_root=project, runner=runner)
    assert exc.value.step == "docker build"
    assert exc.value.stderr == "boom"
    assert exc.value.command[:3] == ["docker", "buildx", "build"]
    assert [e[0] for e in registry.events] == ["auth"]


def test_docker_push_failure_names_the_push_step(project):
    registry = FakeRegistry()
    runner = Runner(fail=lambda cmd: cmd[:2] == ["docker", "push"])
    with pytest.raises(BuildError) as exc:
        build_target(SINGLE, registry=registry, tag=TAG, multi_arch=False,
                     project_root=project, runner=runner)
    assert exc.value.step == "docker push"
    assert exc.value.command == ["docker", "push", "gcr.io/test-project/kestrel:v1.2.3"]
    assert [e[0] for e in registry.events] == ["auth"]


def test_registry_read_back_failure_is_a_build_error(project):
    registry = FakeRegistry(digest_error=RegistryError("no manifest for it"))
    with pytest.raises(BuildError) as exc:
        build_target(SINGLE, registry=registry, tag=TAG, project_root=project, runner=Runner())
    assert exc.value.step == "registry push"
    assert "no manifest for it" in exc.value.stderr


def test_push_authentication_failure_stops_before_the_build(project):
    registry = FakeRegistry(auth_error=DeployManagerError("az login required"))
    runner = Runner()
    with pytest.raises(BuildError) as exc:
        build_target(SINGLE, registry=registry, tag=TAG, project_root=project, runner=runner)
    assert exc.value.step == "registry push"
    assert "az login required" in exc.value.stderr
    assert runner.calls == []


def test_missing_dockerfile_is_refused_by_name(tmp_path):
    with pytest.raises(DeployManagerError, match="Dockerfile.cloudrun does not exist"):
        build_target(SINGLE, registry=FakeRegistry(), tag=TAG, project_root=tmp_path,
                     runner=Runner())


# ---------------------------------------------------------------------------
# Pre-build hooks: staging
# ---------------------------------------------------------------------------


def test_hook_runs_in_a_fresh_directory_and_its_outputs_reach_the_build(project):
    seen: Dict[str, Any] = {}

    def on_hook(cwd: Path) -> None:
        seen["hook_cwd"] = cwd
        seen["hook_cwd_was_empty"] = list(cwd.iterdir()) == []
        _make_wheels(cwd)
        (cwd / "not-declared.txt").write_text("stays behind")

    def on_build(cmd: List[str]) -> None:
        context = Path(cmd[cmd.index("--build-context") + 1].split("=", 1)[1])
        seen["context"] = context
        seen["staged"] = sorted(
            str(p.relative_to(context)) for p in context.rglob("*")
        )

    runner = Runner(on_hook=on_hook, on_build=on_build)
    build_target(MULTI, registry=FakeRegistry(), tag=TAG, project_root=project,
                 runner=runner, pre_build_hooks=(WHEEL_HOOK,))

    hook_call, build_call = runner.calls
    assert hook_call["cmd"] == ["make-wheel"]
    assert seen["hook_cwd_was_empty"] is True
    assert project not in seen["hook_cwd"].parents and seen["hook_cwd"] != project
    build_cmd = build_call["cmd"]
    assert build_cmd[build_cmd.index("--build-context") + 1].startswith(f"{PREBUILD_CONTEXT}=")
    # Only declared outputs are staged.
    assert seen["staged"] == ["wheels", "wheels/pkg-1.0-py3-none-any.whl"]
    # The staging area is removed once the build returns.
    assert not seen["context"].exists()
    assert not seen["hook_cwd"].exists()


def test_hook_for_another_image_does_not_run(project):
    runner = Runner(on_hook=_make_wheels)
    build_target(SINGLE, registry=FakeRegistry(), tag=TAG, project_root=project,
                 runner=runner, pre_build_hooks=(WHEEL_HOOK,))
    assert [call["cwd"] for call in runner.calls] == [None]
    assert "--build-context" not in runner.commands()[0]


def test_each_hook_of_an_image_gets_its_own_directory(project):
    second = PreBuildHook("second", ("kestrel-multi_agent",), ("make-other",), ("other.txt",))
    cwds: List[Path] = []

    def on_hook(cwd: Path) -> None:
        cwds.append(cwd)
        if len(cwds) == 1:
            _make_wheels(cwd)
        else:
            assert not (cwd / "wheels").exists()
            (cwd / "other.txt").write_text("x")

    staged: List[str] = []

    def on_build(cmd: List[str]) -> None:
        context = Path(cmd[cmd.index("--build-context") + 1].split("=", 1)[1])
        staged.extend(sorted(p.name for p in context.iterdir()))

    build_target(MULTI, registry=FakeRegistry(), tag=TAG, project_root=project,
                 runner=Runner(on_hook=on_hook, on_build=on_build),
                 pre_build_hooks=(WHEEL_HOOK, second))
    assert len(set(cwds)) == 2
    assert staged == ["other.txt", "wheels"]


def test_failing_hook_stops_the_build(project):
    runner = Runner(fail=lambda cmd: cmd == ["make-wheel"])
    with pytest.raises(BuildError) as exc:
        build_target(MULTI, registry=FakeRegistry(), tag=TAG, project_root=project,
                     runner=runner, pre_build_hooks=(WHEEL_HOOK,))
    assert exc.value.step == "pre-build hook 'github-app-wheel'"
    assert exc.value.command == ["make-wheel"]
    assert runner.commands() == [["make-wheel"]]


def test_hook_missing_its_declared_output_stops_the_build(project):
    runner = Runner()
    with pytest.raises(BuildError) as exc:
        build_target(MULTI, registry=FakeRegistry(), tag=TAG, project_root=project,
                     runner=runner, pre_build_hooks=(WHEEL_HOOK,))
    assert exc.value.step == "pre-build hook 'github-app-wheel'"
    assert "did not create its declared output 'wheels'" in exc.value.stderr
    assert runner.commands() == [["make-wheel"]]


def test_hook_output_that_is_a_symlink_is_refused(project, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "secret").write_text("not for the build")

    def on_hook(cwd: Path) -> None:
        os.symlink(outside, cwd / "wheels")

    runner = Runner(on_hook=on_hook)
    with pytest.raises(BuildError, match="not a regular file or directory"):
        build_target(MULTI, registry=FakeRegistry(), tag=TAG, project_root=project,
                     runner=runner, pre_build_hooks=(WHEEL_HOOK,))
    assert runner.commands() == [["make-wheel"]]


def test_symlink_nested_in_a_hook_output_is_refused(project, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "secret").write_text("not for the build")

    def on_hook(cwd: Path) -> None:
        _make_wheels(cwd)
        (cwd / "wheels" / "deep").mkdir()
        os.symlink(outside / "secret", cwd / "wheels" / "deep" / "link")

    runner = Runner(on_hook=on_hook)
    with pytest.raises(BuildError) as exc:
        build_target(MULTI, registry=FakeRegistry(), tag=TAG, project_root=project,
                     runner=runner, pre_build_hooks=(WHEEL_HOOK,))
    assert "wheels/deep/link" in exc.value.stderr
    assert runner.commands() == [["make-wheel"]]


def test_dockerfile_reading_the_hook_context_without_a_hook_is_refused(project):
    runner = Runner()
    with pytest.raises(DeployManagerError, match="no \\[\\[build.pre_build\\]\\] hook stages"):
        build_target(MULTI, registry=FakeRegistry(), tag=TAG, project_root=project, runner=runner)
    assert runner.calls == []


def test_hook_for_an_image_whose_dockerfile_never_reads_it_is_refused(project):
    hook = PreBuildHook("stray", ("kestrel",), ("x",), ("out",))
    runner = Runner()
    with pytest.raises(DeployManagerError, match="never reads"):
        build_target(SINGLE, registry=FakeRegistry(), tag=TAG, project_root=project,
                     runner=runner, pre_build_hooks=(hook,))
    assert runner.calls == []


# ---------------------------------------------------------------------------
# Pre-build hooks: declarations
# ---------------------------------------------------------------------------


def _hooks(*entries: Dict[str, Any]):
    return load_pre_build_hooks({"build": {"pre_build": list(entries)}})


def _entry(**overrides: Any) -> Dict[str, Any]:
    entry = {"name": "wheel", "images": ["kestrel"], "command": ["make"], "outputs": ["out"]}
    entry.update(overrides)
    return entry


def test_hook_declaration_loads():
    assert _hooks(_entry()) == (PreBuildHook("wheel", ("kestrel",), ("make",), ("out",)),)


@pytest.mark.parametrize("config", [None, {}, {"build": {}}, {"build": {"pre_build": []}}])
def test_no_hooks_declared(config):
    assert load_pre_build_hooks(config) == ()


@pytest.mark.parametrize(
    "entry, message",
    [
        (_entry(token="x"), "unknown keys token"),
        (_entry(name="Wheel"), "name must be lowercase"),
        (_entry(name=""), "name must be lowercase"),
        (_entry(name=None), "name must be lowercase"),
        (_entry(images=[]), "images must be a non-empty list"),
        (_entry(images="kestrel"), "images must be a non-empty list"),
        (_entry(command=["make", ""]), "command must hold non-empty strings"),
        (_entry(command=["make", 1]), "command must hold non-empty strings"),
        (_entry(outputs=["/abs"]), "must be a relative path"),
        (_entry(outputs=["../up"]), "must be a relative path"),
        (_entry(outputs=["a/../b"]), "must be a relative path"),
        (_entry(outputs=["."]), "must be a relative path"),
        (_entry(outputs=["a//b"]), "must be a relative path"),
        (_entry(outputs=["a\\b"]), "must be a relative path"),
        ("not a table", "must be a table"),
    ],
)
def test_invalid_hook_declaration_is_refused_by_entry(entry, message):
    with pytest.raises(DeployManagerError, match=r"\[\[build.pre_build\]\] entry 1: .*" + message.replace("[", r"\[")):
        _hooks(entry)


def test_duplicate_hook_name_is_refused():
    with pytest.raises(DeployManagerError, match="entry 2: name 'wheel' is used by another hook"):
        _hooks(_entry(), _entry(outputs=["other"]))


@pytest.mark.parametrize("first, second", [("out", "out"), ("out", "out/sub"), ("out/sub", "out")])
def test_overlapping_outputs_for_one_image_are_refused(first, second):
    with pytest.raises(DeployManagerError, match="overlaps"):
        _hooks(_entry(outputs=[first]), _entry(name="other", outputs=[second]))


def test_same_output_for_different_images_is_allowed():
    hooks = _hooks(_entry(), _entry(name="other", images=["kestrel-multi_agent"]))
    assert [hook.name for hook in hooks] == ["wheel", "other"]


@pytest.mark.parametrize(
    "config, message",
    [
        ({"build": "x"}, r"\[build\] in deploy_config.toml must be a table"),
        ({"build": {"pre_build": {"name": "x"}}}, r"must be an array of tables"),
    ],
)
def test_malformed_build_section_is_refused(config, message):
    with pytest.raises(DeployManagerError, match=message):
        load_pre_build_hooks(config)


# ---------------------------------------------------------------------------
# The shipped configuration and Dockerfiles agree
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("config_name", ["deploy_config.toml", "deploy_config.toml.example"])
def test_shipped_hooks_match_the_dockerfiles_that_read_them(config_name):
    """Every image whose Dockerfile reads ``kestrel-prebuild`` has a hook in
    the shipped config, and every hook names an image that reads it.
    ``build_target`` refuses either mismatch; this catches it before CI."""
    with open(REPO_ROOT / config_name, "rb") as fh:
        hooks = load_pre_build_hooks(tomllib.load(fh))
    staged = {image for hook in hooks for image in hook.images}
    reads = {
        target.image_name
        for target in DEFAULT_TARGETS
        if f"from={PREBUILD_CONTEXT}" in (REPO_ROOT / target.dockerfile).read_text()
    }
    assert staged == reads == {"kestrel-multi_agent"}


def test_no_dockerfile_takes_a_build_secret():
    """C3: no BuildKit secret or token mount anywhere in the tree's Dockerfiles."""
    skip = {".git", ".venv", "node_modules", "__pycache__"}
    dockerfiles = []
    for parent, dirnames, filenames in os.walk(REPO_ROOT):
        dirnames[:] = [d for d in dirnames if d not in skip]
        dockerfiles.extend(Path(parent) / f for f in filenames if f.startswith("Dockerfile"))
    assert dockerfiles, "expected Dockerfiles in the repository"
    for path in dockerfiles:
        text = path.read_text(encoding="utf-8")
        assert "type=secret" not in text, path
        assert "github_token" not in text.lower(), path


# ---------------------------------------------------------------------------
# build_all
# ---------------------------------------------------------------------------


def test_build_all_builds_the_default_targets(project):
    registry = FakeRegistry()
    results = build_all(registry=registry, tag=TAG, project_root=project,
                        runner=Runner(on_hook=_make_wheels), pre_build_hooks=(WHEEL_HOOK,))
    assert [r.target.image_name for r in results] == ["kestrel", "kestrel-multi_agent"]
    assert [str(r.image) for r in results] == [
        f"gcr.io/test-project/kestrel@{DIGEST}",
        f"gcr.io/test-project/kestrel-multi_agent@{DIGEST}",
    ]


def test_build_all_respects_explicit_targets(project):
    results = build_all(registry=FakeRegistry(), tag=TAG, targets=[SINGLE],
                        project_root=project, runner=Runner())
    assert [r.target.image_name for r in results] == ["kestrel"]


def test_build_all_attaches_the_built_targets_to_the_first_failure(project):
    runner = Runner(fail=lambda cmd: "docker/Dockerfile.multi_agent" in " ".join(cmd),
                    on_hook=_make_wheels)
    with pytest.raises(BuildError) as exc:
        build_all(registry=FakeRegistry(), tag=TAG, project_root=project, runner=runner,
                  pre_build_hooks=(WHEEL_HOOK,))
    assert [r.target.image_name for r in exc.value.partial_results] == ["kestrel"]


# ---------------------------------------------------------------------------
# The default runner
# ---------------------------------------------------------------------------


def test_default_runner_streams_output_and_passes_stdin_as_text():
    with patch("subprocess.run", return_value=SimpleNamespace(returncode=0)) as run:
        _default_runner(["docker", "login"], input="token", cwd="/x")
    run.assert_called_once_with(
        ["docker", "login"], env=None, input="token", cwd="/x", text=True, check=False
    )


def test_default_runner_without_input_is_not_text_mode():
    with patch("subprocess.run", return_value=SimpleNamespace(returncode=0)) as run:
        _default_runner(["docker", "build"])
    assert run.call_args.kwargs["text"] is False
    assert run.call_args.kwargs["input"] is None


def test_output_reached_through_a_symlinked_parent_is_refused(project, tmp_path_factory):
    """``outputs = ["a/b"]`` with ``a`` a symlink would copy files from
    outside the hook's directory into the build (review, minor)."""
    outside = tmp_path_factory.mktemp("outside")
    (outside / "wheels").mkdir()
    (outside / "wheels" / "stolen.whl").write_text("not the hook's")
    hook = PreBuildHook("nested", ("kestrel-multi_agent",), ("make",), ("a/wheels",))

    def on_hook(cwd: Path) -> None:
        os.symlink(outside, cwd / "a")

    runner = Runner(on_hook=on_hook)
    with pytest.raises(BuildError, match="not a regular file or directory"):
        build_target(MULTI, registry=FakeRegistry(), tag=TAG, project_root=project,
                     runner=runner, pre_build_hooks=(hook,))
    assert runner.commands() == [["make"]]
