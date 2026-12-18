"""Required image installation failures must reach Docker's RUN exit status."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="Executes the Linux image's POSIX installation shell"
)


def _probe_wheel(directory: Path, module: str) -> Path:
    """Make a valid, dependency-free wheel installed by the real uv binary."""
    dist_info = f"{module}-0.0.0.dist-info"
    files = {
        f"{module}/__init__.py": b"",
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.3\nName: {module.replace('_', '-')}\n"
            "Version: 0.0.0\n\n"
        ).encode(),
        f"{dist_info}/WHEEL": (
            "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        ).encode(),
    }
    record = io.StringIO()
    writer = csv.writer(record)
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        writer.writerow((name, "sha256=" + digest.decode(), len(data)))
    writer.writerow((f"{dist_info}/RECORD", "", ""))
    files[f"{dist_info}/RECORD"] = record.getvalue().encode()
    wheel = directory / f"{module}-0.0.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return wheel


def _installation_command(dockerfile_name: str) -> str:
    """Use the actual RUN program; substitute only owned dependency targets."""
    dockerfile = Path(__file__).resolve().parents[2] / "docker" / dockerfile_name
    text = dockerfile.read_text()
    # No credential reaches the build (#4412 L2, au-4412-1 C3): the install
    # step mounts no secret, and multi_agent's private feature arrives as a
    # wheel in the ``kestrel-prebuild`` context a pre-build hook staged.
    opener = {
        "Dockerfile.cloudrun": "RUN <<'EOF'\n",
        "Dockerfile.multi_agent": (
            "RUN --mount=type=bind,from=kestrel-prebuild,source=wheels,"
            "target=/tmp/kestrel-prebuild-wheels <<'EOF'\n"
        ),
    }[dockerfile_name]
    assert text.count(opener) == 1, f"{dockerfile_name} must have one install RUN block"
    command = text.split(opener, 1)[1].split("\nEOF", 1)[0]
    assert "/run/secrets" not in command and "git config" not in command
    command = command.replace("/app/.venv/bin/python", '"$INSTALL_TEST_PYTHON"')
    command = command.replace("/app/.venv", '"$INSTALL_TEST_VENV"')
    core_prefix = 'uv pip install --python "$INSTALL_TEST_PYTHON" '
    core = core_prefix + "'.[mcp-integration]'"
    assert command.count(core) == 1, "The image must install Core's MCP integration extra"
    command = command.replace(core, core_prefix + '"$INSTALL_TEST_CORE"')
    if dockerfile_name == "Dockerfile.multi_agent":
        wheels = "/tmp/kestrel-prebuild-wheels/"
        assert command.count(wheels + "kestrel_feature_github_app-*.whl") == 1
        command = command.replace(wheels, '"$INSTALL_TEST_WHEELS"/')
    return command


def _run_install(tmp_path: Path, *, dockerfile_name: str, failure: str | None):
    assert shutil.which("uv") is not None, "The image installation contract requires uv"
    shell = shutil.which("sh")
    assert shell is not None, "The Linux image installation contract requires a POSIX shell"
    venv = tmp_path / "image venv"
    core = _probe_wheel(tmp_path, "docker_core_probe")
    wheels = tmp_path / "prebuild wheels"
    wheels.mkdir()
    # Named as the github-app hook's wheel is, so the Dockerfile's glob finds it.
    _probe_wheel(wheels, "kestrel_feature_github_app")
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"VIRTUAL_ENV", "PYTHONPATH", "UV_PROJECT_ENVIRONMENT"}
    }
    env.update(
        INSTALL_TEST_VENV=str(venv),
        INSTALL_TEST_PYTHON=str(venv / "bin/python"),
        INSTALL_TEST_CORE=str(core),
        INSTALL_TEST_WHEELS=str(wheels),
        UV_PYTHON=sys.executable,
        UV_PYTHON_DOWNLOADS="never",
        UV_CACHE_DIR=str(tmp_path / "uv-cache"),
    )
    if failure == "venv":
        env["UV_PYTHON"] = str(tmp_path / "missing-python")
    elif failure == "core":
        env["INSTALL_TEST_CORE"] = str(tmp_path / "missing_core-0.0.0-py3-none-any.whl")
    elif failure == "feature":
        # The pre-build hook staged no wheel: the glob matches nothing.
        env["INSTALL_TEST_WHEELS"] = str(tmp_path / "missing-wheels")
    result = subprocess.run(
        [shell, "-c", _installation_command(dockerfile_name)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return result, venv


@pytest.mark.parametrize("dockerfile_name,failure", [
    (dockerfile_name, failure)
    for dockerfile_name, failures in [
        ("Dockerfile.cloudrun", ["venv", "core"]),
        ("Dockerfile.multi_agent", ["venv", "core", "feature"]),
    ]
    for failure in failures
])
def test_required_installation_failure_fails_the_image(tmp_path, dockerfile_name, failure):
    result, _ = _run_install(tmp_path, dockerfile_name=dockerfile_name, failure=failure)
    assert result.returncode != 0, (
        f"Required {failure} installation failed but Docker RUN reported success:\n"
        f"{result.stdout}\n{result.stderr}"
    )
    expected_error = {"venv": "missing-python", "core": "missing_core", "feature": "kestrel_feature_github_app-*.whl"}
    assert expected_error[failure] in result.stderr


@pytest.mark.parametrize("dockerfile_name", ["Dockerfile.cloudrun", "Dockerfile.multi_agent"])
def test_successful_image_installs_required_packages(tmp_path, dockerfile_name):
    result, venv = _run_install(tmp_path, dockerfile_name=dockerfile_name, failure=None)
    assert result.returncode == 0, result.stdout + result.stderr
    installed = subprocess.run(
        [str(venv / "bin/python"), "-I", "-c", "import docker_core_probe" +
         (", kestrel_feature_github_app" if dockerfile_name == "Dockerfile.multi_agent" else "")],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert installed.returncode == 0, installed.stderr
