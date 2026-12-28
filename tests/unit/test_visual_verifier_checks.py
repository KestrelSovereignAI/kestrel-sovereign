"""The real-Docker visual verifiers keep checking under ``python -O`` (#4672).

``python -O`` and ``PYTHONOPTIMIZE`` remove every ``assert`` statement with
the expression it tests, so a verifier written with them reports success
having checked nothing. The verifiers check with ``require`` instead.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERIFIERS = sorted(
    [*ROOT.glob("scripts/verify_visual_*.py"), *ROOT.glob("scripts/visual_*.py")]
)


def _assert_lines(source):
    """Line numbers of assert statements in ``source`` and in every program it embeds.

    A verifier also runs Python inside its containers, passed as a string to
    ``python -c``; an embedded program that parses on its own is checked too,
    whatever interpreter flags the image's Python runs with.
    """
    tree = ast.parse(source)
    found = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            continue
        try:
            embedded = ast.parse(node.value)
        except (SyntaxError, ValueError):
            continue
        found.extend(
            node.lineno + inner.lineno - 1
            for inner in ast.walk(embedded)
            if isinstance(inner, ast.Assert)
        )
    return found


def test_the_verifier_set_is_the_one_this_rule_was_written_for():
    names = {path.name for path in VERIFIERS}
    assert {
        "verify_visual_docker_adapters.py",
        "verify_visual_docker_egress.py",
        "verify_visual_docker_tls.py",
    } <= names


def test_no_visual_verifier_checks_with_an_assert_statement():
    offenders = [
        f"{path.relative_to(ROOT)}:{line}"
        for path in VERIFIERS
        for line in _assert_lines(path.read_text())
    ]
    assert offenders == [], (
        "python -O removes these checks; use "
        "scripts.verify_visual_docker_adapters.require instead"
    )


def test_every_verifier_that_checks_uses_the_one_require():
    """A verifier's own ``require`` could check nothing and pass the test above."""
    import importlib

    from scripts import verify_visual_docker_adapters as adapters

    users = [path for path in VERIFIERS if "require(" in path.read_text()]
    assert {path.name for path in users} >= {
        "verify_visual_docker_egress.py",
        "verify_visual_docker_tls.py",
    }
    for path in users:
        module = importlib.import_module(f"scripts.{path.stem}")
        assert module.require is adapters.require, path.name


def test_an_assert_in_an_embedded_container_program_is_found():
    source = 'PROGRAM = r"""\nimport os\nassert os.sep\n"""\n'
    assert _assert_lines(source) == [3]


def test_require_still_fails_a_run_under_python_optimize():
    program = (
        "import sys\n"
        "from scripts.verify_visual_docker_adapters import AcceptanceCheckFailed, require\n"
        "require(True, 'held')\n"
        "try:\n"
        "    require(False, 'the claim')\n"
        "except AcceptanceCheckFailed as error:\n"
        "    print(sys.flags.optimize, error)\n"
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"PYTHONOPTIMIZE", "PYTHONPATH"}
    }
    completed = subprocess.run(
        [sys.executable, "-O", "-c", program],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "1 the claim"
