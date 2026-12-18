"""CLI tests for ``kestrel deploy build``.

Sub-PR 1.3 of epic #1050; brought under the release contract by #4412 L2.
Exercises argparse wiring and the dispatch into
:mod:`kestrel_sovereign.features.deploy.build`. ``build_all`` is mocked
here; its own behaviour is covered in ``tests/unit/test_deploy_build.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from kestrel_sovereign.cli_deploy import add_deploy_subcommands, cmd_deploy
from kestrel_sovereign.features.deploy.build import (
    DEFAULT_TARGETS,
    BuildError,
    BuildResult,
    PreBuildHook,
)
from kestrel_sovereign.features.deploy.contract import ContractOperation, ImageDigestRef
from kestrel_sovereign.features.deploy.providers.azure_container import AzureContainerProvider
from kestrel_sovereign.features.deploy.providers.cloudrun import CloudRunProvider
from tests.shared.environment_guard import unset_environment

BUILD_ALL = "kestrel_sovereign.features.deploy.build.build_all"
DIGEST = "sha256:" + "b" * 64
HOOK_TOML = (
    "[[build.pre_build]]\n"
    'name = "github-app-wheel"\n'
    'images = ["kestrel-multi_agent"]\n'
    'command = ["make-wheel"]\n'
    'outputs = ["wheels"]\n'
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kestrel")
    sub = p.add_subparsers(dest="command")
    add_deploy_subcommands(sub)
    return p


def _make_args(**overrides):
    """Argparse-like namespace with all build-relevant defaults."""
    base = {
        "target": "build",
        "profile": None,
        "tag": "v1.2.3",
        "lines": 100,
        "json": False,
        "secrets_profile": None,
        "env_file": None,
        "dry_run": False,
        "build_target": None,
        "no_push": False,
        "no_multi_arch": False,
        "build_platforms": None,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """``chdir`` into ``tmp_path`` with a minimal deploy_config.toml.

    Starts without ``GOOGLE_APPLICATION_CREDENTIALS``: a host ``.env`` that
    names a key file the test cannot see would otherwise be cleared by the
    Cloud Run auth path mid-test and trip the environment guard (#3671).
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GCP_PROJECT_ID", raising=False)
    unset_environment(monkeypatch, "GOOGLE_APPLICATION_CREDENTIALS")
    _write_config(tmp_path, '[manager]\ngcp_project_id = "test-project"\n')
    return tmp_path


def _write_config(root: Path, text: str) -> None:
    (root / "deploy_config.toml").write_text(text + "\n" + HOOK_TOML)


def _ok(image_name: str, repository_root: str = "gcr.io/test-project", *, pushed=True):
    target = next(t for t in DEFAULT_TARGETS if t.image_name == image_name)
    repository = f"{repository_root}/{image_name}"
    return BuildResult(
        target=target,
        image_refs=[f"{repository}:v1.2.3"],
        pushed=pushed,
        image=ImageDigestRef(repository, DIGEST) if pushed else None,
        duration_seconds=12.5,
    )


def _run(args, results=None, side_effect=None):
    with patch(BUILD_ALL, return_value=results or [], side_effect=side_effect) as build_all:
        rc = cmd_deploy(args)
    return rc, build_all


# ---------------------------------------------------------------------------
# Argparse wiring
# ---------------------------------------------------------------------------


def test_argparse_build_has_no_default_tag():
    args = _build_parser().parse_args(["deploy", "build"])
    assert args.target == "build"
    # A default tag would be a moving alias (#4412 C1).
    assert args.tag is None
    assert args.build_target is None
    assert args.no_push is False
    assert args.no_multi_arch is False
    assert args.build_platforms is None


def test_argparse_build_all_flags():
    args = _build_parser().parse_args([
        "deploy", "build",
        "--tag", "v1.2.3",
        "--target", "kestrel",
        "--profile", "dev",
        "--no-push",
        "--no-multi-arch",
        "--platforms", "linux/amd64",
        "--json",
    ])
    assert args.tag == "v1.2.3"
    assert args.build_target == "kestrel"
    assert args.secrets_profile == "dev"
    assert args.no_push is True
    assert args.no_multi_arch is True
    assert args.build_platforms == "linux/amd64"
    assert args.json is True


def test_argparse_help_mentions_the_build_flags(capsys):
    with pytest.raises(SystemExit):
        _build_parser().parse_args(["deploy", "--help"])
    out = capsys.readouterr().out
    for flag in ("--no-push", "--no-multi-arch", "--platforms", "--profile", "--tag"):
        assert flag in out


# ---------------------------------------------------------------------------
# Prerequisites: config and tag
# ---------------------------------------------------------------------------


def test_missing_deploy_config_is_refused(tmp_path, monkeypatch, capsys):
    """The config declares the pre-build hooks, so a build needs it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GCP_PROJECT_ID", "env-project")
    rc, build_all = _run(_make_args())
    assert rc == 1
    assert "deploy_config.toml not found" in capsys.readouterr().err
    build_all.assert_not_called()


def test_missing_tag_is_refused(project, capsys):
    rc, build_all = _run(_make_args(tag=None))
    assert rc == 1
    assert "requires --tag" in capsys.readouterr().err
    build_all.assert_not_called()


def test_missing_tag_is_refused_as_json(project, capsys):
    rc, build_all = _run(_make_args(tag=None, json=True))
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["success"] is False
    assert "requires --tag" in payload["error"]
    build_all.assert_not_called()


@pytest.mark.parametrize("tag", ["latest", "current"])
def test_alias_tag_is_refused(project, capsys, tag):
    rc, build_all = _run(_make_args(tag=tag))
    assert rc == 1
    assert f"image tag '{tag}' is a moving alias" in capsys.readouterr().err
    build_all.assert_not_called()


def test_positional_tag_is_honored(project):
    rc, build_all = _run(_make_args(tag=None, profile="v9.9.9"), [_ok("kestrel")])
    assert rc == 0
    assert build_all.call_args.kwargs["tag"] == "v9.9.9"


def test_explicit_tag_wins_over_positional(project):
    rc, build_all = _run(_make_args(tag="v1.0.0", profile="v9.9.9"), [_ok("kestrel")])
    assert rc == 0
    assert build_all.call_args.kwargs["tag"] == "v1.0.0"


def test_declared_hooks_reach_the_build(project):
    rc, build_all = _run(_make_args(), [_ok("kestrel")])
    assert rc == 0
    assert build_all.call_args.kwargs["pre_build_hooks"] == (
        PreBuildHook("github-app-wheel", ("kestrel-multi_agent",), ("make-wheel",), ("wheels",)),
    )


def test_invalid_hook_declaration_is_refused_before_building(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "deploy_config.toml").write_text(
        '[manager]\ngcp_project_id = "test-project"\n'
        '[[build.pre_build]]\nname = "x"\nimages = ["kestrel"]\n'
        'command = ["c"]\noutputs = ["o"]\ntoken = "nope"\n'
    )
    rc, build_all = _run(_make_args())
    assert rc == 1
    assert "unknown keys token" in capsys.readouterr().err
    build_all.assert_not_called()


def test_mistyped_build_context_placeholder_is_refused_before_building(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "deploy_config.toml").write_text(
        '[manager]\ngcp_project_id = "test-project"\n'
        '[[build.pre_build]]\nname = "x"\nimages = ["kestrel"]\n'
        'command = ["prepare", "--repo-root", "{build_contxt}"]\noutputs = ["o"]\n'
    )
    rc, build_all = _run(_make_args())
    assert rc == 1
    assert "command element 3 holds '{build_contxt}'" in capsys.readouterr().err
    build_all.assert_not_called()


# ---------------------------------------------------------------------------
# The unscoped build: one Cloud Run registry
# ---------------------------------------------------------------------------


def test_env_project_picks_the_registry(project, monkeypatch):
    monkeypatch.setenv("GCP_PROJECT_ID", "env-project")
    rc, build_all = _run(_make_args(), [_ok("kestrel")])
    assert rc == 0
    registry = build_all.call_args.kwargs["registry"]
    assert isinstance(registry, CloudRunProvider)
    assert registry.project_id == "env-project"
    assert build_all.call_args.kwargs["profile"] is None
    assert [t.image_name for t in build_all.call_args.kwargs["targets"]] == [
        "kestrel", "kestrel-multi_agent",
    ]


def test_config_project_is_the_fallback(project):
    rc, build_all = _run(_make_args(), [_ok("kestrel")])
    assert rc == 0
    assert build_all.call_args.kwargs["registry"].project_id == "test-project"


def test_placeholder_env_project_is_refused(project, monkeypatch, capsys):
    monkeypatch.setenv("GCP_PROJECT_ID", "your-gcp-project-id")
    rc, build_all = _run(_make_args())
    assert rc == 1
    err = capsys.readouterr().err
    assert "placeholder" in err and "your-gcp-project-id" in err
    build_all.assert_not_called()


def test_no_project_at_all_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GCP_PROJECT_ID", raising=False)
    _write_config(tmp_path, "[manager]\n")
    rc, build_all = _run(_make_args())
    assert rc == 1
    assert "GCP project ID not set" in capsys.readouterr().err
    build_all.assert_not_called()


def test_unscoped_build_ignores_profile_project_disagreement(project):
    """Secrets sync refuses Cloud Run profiles on different projects; one
    unscoped build pushes to ``[manager].gcp_project_id`` regardless."""
    _write_config(
        project,
        '[manager]\ngcp_project_id = "build-registry-project"\n'
        '[profiles.dev]\nprovider = "cloudrun"\ngcp_project_id = "alpha-project"\n'
        '[profiles.prod]\nprovider = "cloudrun"\ngcp_project_id = "beta-project"\n',
    )
    rc, build_all = _run(_make_args(), [_ok("kestrel")])
    assert rc == 0
    assert build_all.call_args.kwargs["registry"].project_id == "build-registry-project"


def test_target_filter(project):
    rc, build_all = _run(_make_args(build_target="kestrel"), [_ok("kestrel")])
    assert rc == 0
    assert [t.image_name for t in build_all.call_args.kwargs["targets"]] == ["kestrel"]


def test_unknown_target_is_refused(project, capsys):
    rc, build_all = _run(_make_args(build_target="bogus"))
    assert rc == 1
    err = capsys.readouterr().err
    assert "unknown build target 'bogus'" in err
    assert "kestrel, kestrel-multi_agent" in err
    build_all.assert_not_called()


def test_push_requires_a_registry_that_declares_push_image(project, monkeypatch, capsys):
    monkeypatch.setattr(
        CloudRunProvider,
        "contract_operations",
        CloudRunProvider.contract_operations - {ContractOperation.PUSH_IMAGE},
    )
    rc, build_all = _run(_make_args())
    assert rc == 1
    assert "push_image" in capsys.readouterr().err
    build_all.assert_not_called()


def test_local_build_does_not_need_push_image(project, monkeypatch):
    monkeypatch.setattr(
        CloudRunProvider,
        "contract_operations",
        CloudRunProvider.contract_operations - {ContractOperation.PUSH_IMAGE},
    )
    rc, build_all = _run(_make_args(no_push=True), [_ok("kestrel", pushed=False)])
    assert rc == 0


# ---------------------------------------------------------------------------
# --profile: the image one profile deploys, on that profile's backend
# ---------------------------------------------------------------------------


def _profiles_config(root: Path) -> None:
    _write_config(
        root,
        '[manager]\ngcp_project_id = "manager-project"\n'
        '[profiles.dev]\nprovider = "cloudrun"\ngcp_project_id = "dev-project"\n'
        'service_name = "kestrel-dev"\nregion = "us-central1"\n'
        '[profiles.host]\nprovider = "cloudrun"\ngcp_project_id = "dev-project"\n'
        'service_name = "kestrel-host"\nregion = "us-central1"\ndeployment_mode = "multi_agent"\n'
        '[profiles.az]\nprovider = "azure_container_apps"\nservice_name = "kestrel-az"\n'
        'region = "westus3"\nregistry = "kestrelacr.azurecr.io"\n'
        '[profiles.az_noreg]\nprovider = "azure_container_apps"\n'
        'service_name = "kestrel-az2"\nregion = "westus3"\n',
    )


def _targets(build_all) -> list:
    return [(t.image_name, t.dockerfile) for t in build_all.call_args.kwargs["targets"]]


def test_profile_build_targets_that_profiles_registry_and_image(project):
    _profiles_config(project)
    rc, build_all = _run(_make_args(secrets_profile="dev"), [_ok("kestrel", "gcr.io/dev-project")])
    assert rc == 0
    kwargs = build_all.call_args.kwargs
    assert kwargs["registry"].project_id == "dev-project"
    assert kwargs["profile"].service_name == "kestrel-dev"
    assert _targets(build_all) == [("kestrel", Path("docker/Dockerfile.cloudrun"))]


def test_multi_agent_profile_builds_the_multi_agent_image(project):
    _profiles_config(project)
    rc, build_all = _run(
        _make_args(secrets_profile="host"), [_ok("kestrel-multi_agent", "gcr.io/dev-project")]
    )
    assert rc == 0
    assert _targets(build_all) == [("kestrel-multi_agent", Path("docker/Dockerfile.multi_agent"))]


# An application other than Kestrel (Frinz): its own image name and
# Dockerfiles, one agent profile and one multi_agent profile (#4412 L2c).
APP_CONFIG = (
    '[manager]\ngcp_project_id = "manager-project"\nimage_name = "frinz"\n'
    '[profiles.frinz-dev]\nprovider = "cloudrun"\ngcp_project_id = "dev-project"\n'
    'service_name = "frinz-dev"\nregion = "us-central1"\ndockerfile = "Dockerfile"\n'
    '[profiles.frinz-host]\nprovider = "cloudrun"\ngcp_project_id = "dev-project"\n'
    'service_name = "frinz-host"\nregion = "us-central1"\ndeployment_mode = "multi_agent"\n'
    'dockerfile = "deploy/Dockerfile.host"\n'
)


def test_profile_builds_its_own_image_from_its_own_dockerfile(project):
    _write_config(project, APP_CONFIG)
    rc, build_all = _run(_make_args(secrets_profile="frinz-dev"))
    assert rc == 0
    assert _targets(build_all) == [("frinz", Path("Dockerfile"))]


def test_multi_agent_profile_dockerfile_wins_over_the_mode_default(project):
    _write_config(project, APP_CONFIG)
    rc, build_all = _run(_make_args(secrets_profile="frinz-host"))
    assert rc == 0
    assert _targets(build_all) == [("frinz-multi_agent", Path("deploy/Dockerfile.host"))]


def test_profile_dockerfile_wins_even_for_a_default_target_name(project):
    """A profile naming ``kestrel`` with its own Dockerfile builds that
    Dockerfile, not ``DEFAULT_TARGETS``' one for the same name."""
    _write_config(
        project,
        '[manager]\ngcp_project_id = "manager-project"\n'
        '[profiles.dev]\nprovider = "cloudrun"\ngcp_project_id = "dev-project"\n'
        'service_name = "kestrel-dev"\nregion = "us-central1"\n'
        'dockerfile = "docker/Dockerfile.custom"\n',
    )
    rc, build_all = _run(_make_args(secrets_profile="dev"))
    assert rc == 0
    assert _targets(build_all) == [("kestrel", Path("docker/Dockerfile.custom"))]


@pytest.mark.parametrize("dockerfile", ["1", '""', "[]"])
def test_profile_without_a_usable_dockerfile_is_refused_by_name(project, capsys, dockerfile):
    """A non-string or empty ``dockerfile`` is refused naming the profile,
    not a ``TypeError`` traceback or a build of the context directory."""
    _write_config(project, APP_CONFIG.replace('dockerfile = "Dockerfile"', f"dockerfile = {dockerfile}"))
    rc, build_all = _run(_make_args(secrets_profile="frinz-dev"))
    assert rc == 1
    assert "profile 'frinz-dev' dockerfile must be a non-empty path" in capsys.readouterr().err
    build_all.assert_not_called()


def test_profile_build_target_is_the_image_its_release_reads_back(project):
    """One source: the target is named by ``image_name_for``, the name a
    release reads the digest of."""
    _write_config(project, APP_CONFIG)
    with patch(
        "kestrel_sovereign.features.deploy.core.DeployManagerCore.image_name_for",
        return_value="named-by-image-name-for",
    ):
        rc, build_all = _run(_make_args(secrets_profile="frinz-dev"))
    assert rc == 0
    assert _targets(build_all) == [("named-by-image-name-for", Path("Dockerfile"))]


def test_unscoped_build_is_the_default_targets_whatever_the_profiles_say(project):
    _write_config(project, APP_CONFIG)
    rc, build_all = _run(_make_args(), [_ok("kestrel")])
    assert rc == 0
    assert build_all.call_args.kwargs["targets"] == list(DEFAULT_TARGETS)
    assert build_all.call_args.kwargs["profile"] is None


FRINZ_HOOK_TOML = (
    "[[build.pre_build]]\n"
    'name = "catalog-contracts-wheel"\n'
    'images = ["frinz"]\n'
    'command = ["make-contract-wheel"]\n'
    'outputs = ["private-wheels"]\n'
)


def test_profile_build_runs_only_the_hooks_for_its_image(project, capsys):
    """End to end through ``build_all`` (not mocked): ``--profile frinz-dev
    --no-push`` runs the hook declared for ``frinz``, not the one declared
    for ``kestrel-multi_agent``, then builds ``Dockerfile`` as ``frinz``."""
    _write_config(project, APP_CONFIG + FRINZ_HOOK_TOML)
    (project / "Dockerfile").write_text(
        "FROM scratch\n"
        "COPY --from=kestrel-prebuild private-wheels/ /app/.private-wheels/\n"
    )
    calls = []

    def runner(cmd, *, env=None, input=None, cwd=None):
        calls.append((list(cmd), cwd))
        if cwd is not None:
            (Path(cwd) / "private-wheels").mkdir()
            (Path(cwd) / "private-wheels" / "contracts-1.0-py3-none-any.whl").write_text("w")
        return SimpleNamespace(returncode=0, stderr="")

    with patch("kestrel_sovereign.features.deploy.build._default_runner", runner):
        rc = cmd_deploy(_make_args(secrets_profile="frinz-dev", no_push=True))
    assert rc == 0, capsys.readouterr().err
    hooks_run = [cmd for cmd, cwd in calls if cwd is not None]
    assert hooks_run == [["make-contract-wheel"]]
    (build,) = [cmd for cmd, cwd in calls if cwd is None]
    assert Path(build[build.index("-f") + 1]).resolve() == (project / "Dockerfile").resolve()
    assert build[build.index("-t") + 1] == "gcr.io/dev-project/frinz:v1.2.3"
    assert "-> gcr.io/dev-project/frinz:v1.2.3" in capsys.readouterr().out


def test_azure_profile_builds_into_its_registry(project, monkeypatch, capsys):
    _profiles_config(project)
    monkeypatch.setenv("AZURE_SUBSCRIPTION_ID", "00000000-0000-0000-0000-000000000001")
    monkeypatch.setenv("AZURE_RESOURCE_GROUP", "kestrel-rg")
    rc, build_all = _run(
        _make_args(secrets_profile="az"), [_ok("kestrel", "kestrelacr.azurecr.io")]
    )
    assert rc == 0
    assert isinstance(build_all.call_args.kwargs["registry"], AzureContainerProvider)
    assert "-> kestrelacr.azurecr.io/kestrel:v1.2.3" in capsys.readouterr().out


def test_azure_profile_without_a_registry_is_refused(project, monkeypatch, capsys):
    _profiles_config(project)
    monkeypatch.setenv("AZURE_SUBSCRIPTION_ID", "00000000-0000-0000-0000-000000000001")
    monkeypatch.setenv("AZURE_RESOURCE_GROUP", "kestrel-rg")
    rc, build_all = _run(_make_args(secrets_profile="az_noreg"))
    assert rc == 1
    assert "registry" in capsys.readouterr().err
    build_all.assert_not_called()


def test_profile_and_target_together_are_refused(project, capsys):
    _profiles_config(project)
    rc, build_all = _run(_make_args(secrets_profile="dev", build_target="kestrel"))
    assert rc == 1
    assert "drop --target" in capsys.readouterr().err
    build_all.assert_not_called()


def test_unknown_profile_is_refused(project, capsys):
    _profiles_config(project)
    rc, build_all = _run(_make_args(secrets_profile="nope"))
    assert rc == 1
    assert "nope" in capsys.readouterr().err
    build_all.assert_not_called()


# ---------------------------------------------------------------------------
# Flags reaching build_all
# ---------------------------------------------------------------------------


def test_push_defaults_to_two_platform_multi_arch(project):
    rc, build_all = _run(_make_args(), [_ok("kestrel")])
    kwargs = build_all.call_args.kwargs
    assert (kwargs["push"], kwargs["multi_arch"], kwargs["platforms"]) == (
        True, True, ("linux/amd64", "linux/arm64"),
    )


def test_no_push_defaults_to_one_platform(project, capsys):
    rc, build_all = _run(_make_args(no_push=True), [_ok("kestrel", pushed=False)])
    assert rc == 0
    kwargs = build_all.call_args.kwargs
    assert (kwargs["push"], kwargs["platforms"]) == (False, ("linux/amd64",))
    assert "(local only)" in capsys.readouterr().out


def test_no_multi_arch_propagates(project):
    rc, build_all = _run(_make_args(no_multi_arch=True), [_ok("kestrel")])
    assert build_all.call_args.kwargs["multi_arch"] is False


def test_platforms_are_split(project):
    rc, build_all = _run(_make_args(build_platforms=" linux/arm64 , "), [_ok("kestrel")])
    assert build_all.call_args.kwargs["platforms"] == ("linux/arm64",)


def test_empty_platforms_are_refused(project, capsys):
    rc, build_all = _run(_make_args(build_platforms=" , "))
    assert rc == 1
    assert "--platforms must be a non-empty" in capsys.readouterr().err
    build_all.assert_not_called()


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def test_pretty_output_reports_each_pushed_digest(project, capsys):
    rc, _ = _run(_make_args(), [_ok("kestrel"), _ok("kestrel-multi_agent")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "building kestrel: docker/Dockerfile.cloudrun -> gcr.io/test-project/kestrel:v1.2.3" in out
    assert f"built kestrel in 12.5s (pushed as gcr.io/test-project/kestrel@{DIGEST})" in out
    assert "built kestrel-multi_agent in 12.5s" in out
    assert "2 built, 0 errors" in out


def test_json_output_carries_the_digest(project, capsys):
    rc, _ = _run(_make_args(json=True), [_ok("kestrel")])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert payload == {
        "success": True,
        "tag": "v1.2.3",
        "results": [
            {
                "image_name": "kestrel",
                "image_refs": ["gcr.io/test-project/kestrel:v1.2.3"],
                "image": f"gcr.io/test-project/kestrel@{DIGEST}",
                "pushed": True,
                "duration_seconds": 12.5,
            }
        ],
    }


def _failure():
    err = BuildError(
        "gcr.io/test-project/kestrel-multi_agent:v1.2.3",
        ["docker", "buildx", "build", "."],
        "boom",
        step="docker build",
    )
    err.partial_results = [_ok("kestrel")]
    return err


def test_build_error_reports_partial_results(project, capsys):
    rc, _ = _run(_make_args(), side_effect=_failure())
    captured = capsys.readouterr()
    assert rc == 1
    assert "built kestrel in 12.5s" in captured.out
    assert "error: docker build failed for gcr.io/test-project/kestrel-multi_agent:v1.2.3" in captured.err
    assert "boom" in captured.err


def test_build_error_as_json(project, capsys):
    rc, _ = _run(_make_args(json=True), side_effect=_failure())
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["success"] is False
    assert payload["error"] == {
        "step": "docker build",
        "image_ref": "gcr.io/test-project/kestrel-multi_agent:v1.2.3",
        "command": ["docker", "buildx", "build", "."],
        "stderr": "boom",
    }
    assert [r["image_name"] for r in payload["results"]] == ["kestrel"]


def test_docker_not_installed_is_a_friendly_error(project, capsys):
    rc, _ = _run(_make_args(), side_effect=FileNotFoundError("docker"))
    assert rc == 1
    assert "build failed: docker" in capsys.readouterr().err
