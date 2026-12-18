"""The unit gates must install and retain the providers used by regressions."""

import ast
import shlex
from itertools import pairwise
from pathlib import Path

import yaml


def test_unit_jobs_use_the_same_locked_provider_dependencies():
    workflow = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / '.github/workflows/ci.yml').read_text())
    steps = {
        step['name']: shlex.split(step['run'])
        for step in workflow['jobs']['unit-tests']['steps']
        if 'name' in step and 'run' in step
    }
    install = steps['Install dependencies']
    assert install[:2] == ['uv', 'sync']
    assert '--frozen' in install
    assert {value for flag, value in pairwise(install) if flag == '--extra'} >= {
        'cloud', 'claude-plan',
    }
    assert steps['Run unit tests'][:4] == ['uv', 'run', '--no-sync', 'pytest']
    validate = steps['Validate provider test dependencies']
    assert validate[:5] == ['uv', 'run', '--no-sync', 'python', '-c']
    code = ast.parse(validate[5])
    imports = {alias.name for node in ast.walk(code) if isinstance(node, ast.Import)
               for alias in node.names}
    assert {'claude_agent_sdk', 'google.cloud.run_v2', 'azure.mgmt.appcontainers'} <= imports
