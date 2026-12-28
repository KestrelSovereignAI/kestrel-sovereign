"""Starting this repository's pytest writes nothing to the home folder.

``arize-phoenix-client`` registers an autoloaded pytest plugin. Loading it
imports ``phoenix``, whose config module creates ``~/.phoenix`` when it is
imported. That happened at the start of every test run, before any conftest,
until ``pyproject.toml``'s ``addopts`` blocked the plugin (#4695).
"""

import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def test_pytest_startup_leaves_the_home_folder_empty(tmp_path):
    if not any(ep.name == "phoenix" for ep in entry_points(group="pytest11")):
        pytest.skip("arize-phoenix-client's pytest plugin is not installed; nothing would write ~/.phoenix")
    home = tmp_path / "home"
    home.mkdir()
    (tmp_path / "test_trivial.py").write_text("def test_trivial():\n    pass\n")
    environment = {name: value for name, value in os.environ.items()
                   if name not in ("PYTEST_ADDOPTS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD", "PHOENIX_WORKING_DIR")}
    environment["HOME"] = str(home)

    run = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "--noconftest", "-p", "no:cacheprovider",
         "-c", str(REPO / "pyproject.toml"), "--rootdir", str(tmp_path), str(tmp_path / "test_trivial.py")],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=120, check=False)

    assert run.returncode == 0, run.stdout + run.stderr
    assert "1 test collected" in run.stdout, run.stdout
    assert sorted(path.name for path in home.iterdir()) == []
