"""Managed container images run under an init that reaps orphans (#4514).

Without an init, ``exec uvicorn`` makes Kestrel PID 1, and grandchildren that
outlive their subprocess parent stay zombies forever.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
TINI_ENTRYPOINT = ["/usr/bin/tini", "--"]


def _instructions(dockerfile: str) -> list[tuple[str, str]]:
    """Top-level instructions of the final stage, continuation lines joined."""

    text = (REPO_ROOT / dockerfile).read_text(encoding="utf-8")
    logical = re.sub(r"\\\n", " ", text)
    stages: list[list[tuple[str, str]]] = [[]]
    for line in logical.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        keyword, _, argument = stripped.partition(" ")
        keyword = keyword.upper()
        if keyword == "FROM":
            stages.append([])
        stages[-1].append((keyword, argument.strip()))
    return stages[-1]


@pytest.mark.parametrize(
    ("dockerfile", "command"),
    [
        ("docker/Dockerfile.cloudrun", ["/app/docker/cloudrun_entrypoint.sh"]),
        ("docker/Dockerfile.multi_agent", ["/app/docker/multi_agent_entrypoint.sh"]),
    ],
)
def test_uvicorn_images_run_under_tini(dockerfile, command):
    instructions = _instructions(dockerfile)

    installs_tini = any(
        keyword == "RUN"
        and "apt-get install" in argument
        and re.search(r"(?<![\w-])tini(?![\w-])", argument)
        for keyword, argument in instructions
    )
    assert installs_tini, f"{dockerfile} does not install tini"

    entrypoints = [json.loads(arg) for kw, arg in instructions if kw == "ENTRYPOINT"]
    assert entrypoints and entrypoints[-1] == TINI_ENTRYPOINT, (
        f"{dockerfile} must make tini PID 1 with ENTRYPOINT {TINI_ENTRYPOINT}"
    )

    commands = [json.loads(arg) for kw, arg in instructions if kw == "CMD"]
    assert commands and commands[-1] == command
