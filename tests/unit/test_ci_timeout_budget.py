"""Each pytest tier's time budget must outlast a slow runner (#3212, #3330).

Three integration budgets in a row were sized to the worst runner ratio
seen so far — 10, then 20, then 30 — and each was taught its successor
by killing a passing run. The unit tier then repeated the lesson at 20
min (#3330): a slow runner killed a healthy suite mid-session, and the
runner's kill left no traceback for the two tests it named as failed.

So each tier declares the inputs to its argument next to the number, in
a `budget-basis(<tier>)` marker, and this asserts the relation between
them. It is deliberately not an assertion that a budget equals some
literal: a test that pins the literal only says the literal has not
changed, which is the one thing a reader can already see.
"""

from __future__ import annotations

from contextlib import contextmanager
import faulthandler
import json
import re
import shlex
import threading

import pytest
import yaml

from tests.shared.stall_sampler import THREAD_NAME, StallSampler
from tests.utils.ci_budget import CI_WORKFLOW, budget_basis_pattern


# What the step still has to do once pytest returns. Measured on the
# event in #3212: pytest printed its summary at 29:49 and the runner
# killed the step at 30:00 — eleven seconds of teardown and reporting.
_POST_SUITE_MARGIN_MINUTES = 1.0

# (tier named in `budget-basis(<tier>)`, ci.yml job id, suite path)
_TIERS = [
    ("unit", "unit-tests", "tests/unit/"),
    ("integration", "integration-tests", "tests/integration/"),
    ("mcp", "mcp-permission-seam", "tests/integration/test_mcp_permission_boundary.py"),
]


def _basis(tier: str) -> re.Match[str]:
    match = budget_basis_pattern(tier).search(CI_WORKFLOW.read_text())
    assert match is not None, f"budget-basis({tier}) marker missing"
    return match


def _suite_step(job: str, suite: str) -> dict:
    """The step in *job* that runs *suite*."""
    workflow = yaml.safe_load(CI_WORKFLOW.read_text())
    steps = workflow["jobs"][job]["steps"]
    running = [
        step for step in steps if f"pytest {suite}" in str(step.get("run", ""))
    ]
    assert len(running) == 1, (
        f"expected exactly one step in {job} running {suite}, "
        f"found {len(running)}"
    )
    return running[0]


def _step_timeout(job: str, suite: str) -> int:
    """The `timeout-minutes` the runner enforces on that step."""
    timeout = _suite_step(job, suite).get("timeout-minutes")
    assert timeout is not None, f"the {suite} step declares no timeout-minutes"
    return int(timeout)


def _pytest_deadlines(tier: str, job: str, suite: str) -> tuple[float, float]:
    """`(session deadline, longest a single test may run)` in minutes."""
    run = str(_suite_step(job, suite)["run"])
    session = re.search(r"--session-timeout=(\d+)", run)
    per_test = re.search(r"--timeout=(\d+)", run)
    assert session is not None, (
        f"the {suite} step has no --session-timeout: without it a slow run "
        f"is killed by the runner, which prints no FAILED line or traceback "
        f"(#3212, #3330)"
    )
    assert per_test is not None, f"the {suite} step has no per-test --timeout"

    # The CLI value is the default ceiling; a marker may raise it, up to
    # the declared `longest-test` that the tier's conftest enforces.
    longest = max(int(per_test[1]), int(_basis(tier)["longest_test"]))
    return int(session[1]) / 60, longest / 60


def test_each_tier_has_its_own_marker():
    """Markers are keyed by tier, so neither tier can read the other's.

    A bare `budget-basis:` search returns whichever tier comes first in
    the file; with two tiers that silently hands one the other's inputs.
    """
    text = CI_WORKFLOW.read_text()
    assert not re.search(r"budget-basis:", text), (
        "an untiered `budget-basis:` marker is ambiguous; "
        "write `budget-basis(<tier>):`"
    )
    for tier, _, _ in _TIERS:
        assert len(budget_basis_pattern(tier).findall(text)) == 1, (
            f"expected exactly one budget-basis({tier}) marker"
        )


@pytest.mark.parametrize(("tier", "job", "suite"), _TIERS)
def test_the_budget_basis_is_declared_and_parsable(tier, job, suite):
    """The positive control.

    Without it, a renamed or deleted marker would make the assertions
    below vacuous and the gate would pass by finding nothing.
    """
    match = _basis(tier)
    assert float(match["slowest"]) > 0
    assert float(match["ratio"]) >= 1.0
    assert int(match["samples"]) >= 5, "too few samples to call anything worst"
    assert int(match["longest_test"]) > 0


@pytest.mark.parametrize(("tier", "job", "suite"), _TIERS)
def test_the_budget_outlasts_the_slowest_run_on_the_slowest_runner(
    tier, job, suite
):
    """The invariant the last four budgets each violated in turn.

    A healthy suite's worst credible wall time is the slowest pass ever
    observed, run on the slowest runner ever observed. A budget under
    that number does not bound a hang — it discards passing work, and
    reports the loss as a test failure.
    """
    match = _basis(tier)
    worst_credible = float(match["slowest"]) * float(match["ratio"])

    session_deadline, _ = _pytest_deadlines(tier, job, suite)

    assert session_deadline >= worst_credible, (
        f"the {tier} suite is stopped after {session_deadline:.0f} min, "
        f"but a healthy run on the slowest observed runner takes up to "
        f"{worst_credible:.1f} min ({match['slowest']} x {match['ratio']}). "
        f"Raise --session-timeout, or re-measure and update "
        f"`budget-basis({tier})`."
    )


@pytest.mark.parametrize(("tier", "job", "suite"), _TIERS)
def test_pytest_reaches_its_own_deadline_before_the_runner_kills_the_step(
    tier, job, suite
):
    """Whichever deadline fires first decides what the failure looks like.

    pytest's own says `session-timeout: N sec exceeded` and still prints
    its FAILURES section and short summary. The runner's says
    `##[error]The action ... has timed out` with no traceback anywhere,
    which is why #3330's red named two failing tests and gave nothing to
    diagnose them with. So pytest has to get there first.

    It checks its deadline BETWEEN tests, not during one, so a run that
    crosses it inside a test keeps going until that test ends — up to
    that test's own ceiling, which a `@pytest.mark.timeout` marker may
    raise above the command line's. The runner's budget has to clear
    all of it, plus the teardown that still runs after pytest returns.
    """
    session_deadline, longest_test = _pytest_deadlines(tier, job, suite)
    runner_budget = _step_timeout(job, suite)

    latest_pytest_can_stop = session_deadline + longest_test
    required = latest_pytest_can_stop + _POST_SUITE_MARGIN_MINUTES

    assert runner_budget >= required, (
        f"the runner kills the {tier} step at {runner_budget} min, but "
        f"pytest may not stop until {latest_pytest_can_stop:.0f} min "
        f"({session_deadline:.0f} session + {longest_test:.0f} for a test "
        f"already running, marker overrides included), and the step still "
        f"has ~{_POST_SUITE_MARGIN_MINUTES:.0f} min of teardown after that. "
        f"The runner would win the race and report a timeout with no "
        f"traceback."
    )


def test_mcp_lane_runs_the_actual_host_process_restart_campaign():
    """Installed MCP CI must not omit host/auth/restore and approval restart."""
    step = _suite_step('mcp-permission-seam', 'tests/integration/test_mcp_permission_boundary.py')
    assert 'tests/integration/test_mcp_permission_host_restart.py' in shlex.split(step['run'])
    assert 'tests/integration/test_mcp_permission_unknown_restart.py' in shlex.split(step['run'])
    assert 'tests/integration/test_tool_effect_host_boot.py' in shlex.split(step['run'])
    assert 'tests/integration/test_a2a_native_permission_cognition.py' in shlex.split(step['run'])
    assert ('tests/unit/test_async_ownership.py::'
        'test_repeated_withdrawal_does_not_accumulate_completion_callbacks') in shlex.split(step['run'])
    job = yaml.safe_load(CI_WORKFLOW.read_text())['jobs']['mcp-permission-seam']
    installations = [shlex.split(item['run']) for item in job['steps']
        if str(item.get('run', '')).startswith('uv sync ')]
    assert len(installations) == 1
    installation = installations[0]
    assert installation[installation.index('--python') + 1] == '3.14'


@pytest.mark.asyncio
async def test_owned_process_shutdown_preserves_full_original_diagnostic(tmp_path):
    """A native fixture process proves log retention, not Core shutdown success."""
    import asyncio
    import sys
    from tests.integration.test_mcp_permission_host_restart import RunningHost

    diagnostic = ('owned-prefix-' * 400) + '\nowned original shutdown failure\n' + ('owned-suffix-' * 400)
    log_path = tmp_path / 'failed-shutdown.log'
    with log_path.open('wb') as log:
        process = await asyncio.create_subprocess_exec(sys.executable, '-I', '-c',
            'import sys; sys.stdout.write(sys.argv[1])', diagnostic,
            stdout=log, stderr=asyncio.subprocess.STDOUT)
        await process.wait()
    host = RunningHost({'pid': process.pid}, process, log_path)
    with pytest.raises(AssertionError) as raised:
        await host.stop()
    assert all(line in str(raised.value) for line in diagnostic.splitlines())


def test_native_mcp_host_carries_the_documented_ci_sqlite_budget(tmp_path, monkeypatch):
    from tests.integration.test_mcp_permission_host_restart import owned_host_environment

    setting = 'KESTREL_AIOSQLITE_WORKER_SHUTDOWN_TIMEOUT_S'
    jobs = yaml.safe_load(CI_WORKFLOW.read_text())['jobs']
    configured = jobs['integration-tests']['env'][setting]
    assert jobs['mcp-permission-seam']['env'][setting] == configured
    assert jobs['native-postgres-tests']['env'][setting] == configured
    monkeypatch.setenv(setting, configured)
    monkeypatch.setenv('UNOWNED_OPERATOR_SETTING', 'must-not-cross')
    environment = owned_host_environment(tmp_path, api_key='owned-api', data_key='owned-data')
    assert environment[setting] == configured
    assert environment['HOME'] == environment['KESTREL_HOME'] == str(tmp_path)
    assert 'UNOWNED_OPERATOR_SETTING' not in environment
    monkeypatch.delenv(setting)
    assert setting not in owned_host_environment(tmp_path, api_key='owned-api', data_key='owned-data')


def test_owned_lifespan_observer_reports_original_pending_shutdown(tmp_path):
    """A child owns its timer; the parent's pytest backstop stays armed."""
    from tests.shared.child_pytest import run_child_pytest

    result = run_child_pytest(tmp_path, conftest='',
        test_file='test_lifespan_diagnostics.py',
        source='''from tests.unit.test_ci_timeout_budget import _assert_original_shutdown_diagnostics

def test_original_shutdown(tmp_path, capfd, caplog):
    _assert_original_shutdown_diagnostics(tmp_path, capfd, caplog)
''', args=['test_lifespan_diagnostics.py', '-q'], timeout=15)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize('interval', [0, -1, float('nan'), float('inf')])
def test_owned_lifespan_observer_requires_finite_positive_interval(tmp_path, interval):
    from tests.integration.mcp_permission_host import ObservedHost

    with pytest.raises(ValueError, match='finite and positive'):
        ObservedHost(None, 'unused', tmp_path, shutdown_trace_interval=interval)


@contextmanager
def _process_crash_timer_untouched(owner):
    """Fail if anything changes the process-wide crash timer while ``owner`` runs.

    tests/shared/hang_backstop.py (#3669) owns faulthandler's one timer. A call
    to either entry point raises where it is made and is recorded with its
    thread, so one made on a background thread, whose exception that thread
    alone sees, still fails the block when it ends.
    """
    calls = []

    def process_timer_is_not_owned(*args, **kwargs):
        calls.append(threading.current_thread().name)
        raise AssertionError(f'{owner} changed the process-wide crash timer')

    with pytest.MonkeyPatch.context() as boundary:
        boundary.setattr(faulthandler, 'dump_traceback_later', process_timer_is_not_owned)
        boundary.setattr(faulthandler, 'cancel_dump_traceback_later', process_timer_is_not_owned)
        yield
    assert not calls, (
        f'{owner} changed the process-wide crash timer, on thread(s) {calls}'
    )


def _sample_under_the_crash_timer_guard(sampler_class, path):
    """A stall sampler's whole life, start to stop, inside the guard.

    It sees a held GIL and a slow collection, so its sampling thread and its
    gc callback both run the paths that write records.
    """
    from tests.shared.stall_probes import collect_slowly, hold_gil

    with path.open('w', encoding='utf-8') as stream:
        with _process_crash_timer_untouched('Stall sampler'):
            sampler = sampler_class(stream, worker='guarded')
            sampler.start()
            try:
                hold_gil(0.8)
                collect_slowly(0.3)
                # Let the sampler resume and write what it saw.
                threading.Event().wait(0.3)
            finally:
                sampler.stop()
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def test_the_stall_sampler_leaves_the_process_crash_timer_alone(tmp_path):
    """rv-4321-1: the hang backstop stays the timer's only owner (#4321)."""
    records = _sample_under_the_crash_timer_guard(StallSampler, tmp_path / 'stalls.jsonl')

    kinds = [record['kind'] for record in records]
    assert 'stall' in kinds and 'gc' in kinds, records


def test_the_crash_timer_guard_reaches_the_stall_samplers_thread(tmp_path):
    """The positive control: a sampler that arms the timer is caught.

    Its thread swallows the guard's exception, as a sampling loop could, so
    only the guard's record of the call can fail the test.
    """

    class ArmsTheCrashTimer(StallSampler):
        def _tick(self, previous, current):
            super()._tick(previous, current)
            try:
                faulthandler.dump_traceback_later(3600)
            except AssertionError:
                pass

    with pytest.raises(AssertionError) as raised:
        _sample_under_the_crash_timer_guard(ArmsTheCrashTimer, tmp_path / 'stalls.jsonl')
    assert str(raised.value).startswith(
        f"Stall sampler changed the process-wide crash timer, on thread(s) ['{THREAD_NAME}'"
    ), raised.value


async def _wait_for_original_shutdown_snapshots(caplog):
    import asyncio

    loop = asyncio.get_running_loop()
    deadline = loop.time() + 1
    while caplog.text.count('Owned shutdown snapshot') < 2 and loop.time() < deadline:
        await asyncio.sleep(0.01)


def _assert_original_shutdown_diagnostics(tmp_path, capfd, caplog):
    """Real ASGI lifespan diagnostics; this is not a Core boot/retirement test."""
    from contextlib import asynccontextmanager
    from fastapi import FastAPI
    from starlette.testclient import TestClient
    from tests.integration.mcp_permission_host import ObservedHost

    phases = []

    @asynccontextmanager
    async def lifespan(app):
        phases.append('startup')
        yield
        await _wait_for_original_shutdown_snapshots(caplog)
        phases.append('shutdown')

    observed = ObservedHost(FastAPI(lifespan=lifespan), 'unused', tmp_path,
        shutdown_trace_interval=0.025)
    with _process_crash_timer_untouched('Lifespan observer'):
        with TestClient(observed):
            assert phases == ['startup']
    assert phases == ['startup', 'shutdown']
    diagnostic = capfd.readouterr().err
    assert 'threading.py' in diagnostic and 'File "' in diagnostic
    assert 'Owned shutdown thread:' in caplog.text
    assert 'Owned shutdown pending task:' in caplog.text
    assert 'Owned shutdown await:' in caplog.text
    assert 'lifespan' in caplog.text
    assert caplog.text.count('Owned shutdown snapshot') >= 2
    # The timer is scoped to that original lifespan, not left for another app.
    import time
    time.sleep(0.06)
    assert capfd.readouterr().err == ''


@pytest.mark.asyncio
@pytest.mark.parametrize('fail_shutdown', [False, True])
async def test_owned_lifespan_observer_retires_pending_callback_on_every_exit(
    tmp_path, caplog, fail_shutdown,
):
    """A completed lifespan cannot inspect another lifetime on the same loop."""
    import asyncio
    from contextlib import asynccontextmanager
    from fastapi import FastAPI
    from tests.integration.mcp_permission_host import ObservedHost

    failure = RuntimeError('original owned lifespan shutdown failure')

    @asynccontextmanager
    async def lifespan(app):
        yield
        await _wait_for_original_shutdown_snapshots(caplog)
        if fail_shutdown:
            raise failure

    messages = asyncio.Queue()
    started = asyncio.Event()
    sent = []

    async def send(message):
        sent.append(message['type'])
        if message['type'] == 'lifespan.startup.complete':
            started.set()

    observed = ObservedHost(FastAPI(lifespan=lifespan), 'unused', tmp_path,
        shutdown_trace_interval=0.025)
    serving = asyncio.create_task(observed(
        {'type': 'lifespan', 'asgi': {'version': '3.0'}}, messages.get, send))
    try:
        messages.put_nowait({'type': 'lifespan.startup'})
        await asyncio.wait_for(started.wait(), timeout=1)
        messages.put_nowait({'type': 'lifespan.shutdown'})
        if fail_shutdown:
            with pytest.raises(RuntimeError) as raised:
                await asyncio.wait_for(serving, timeout=1)
            assert raised.value is failure
        else:
            await asyncio.wait_for(serving, timeout=1)
        assert sent == ['lifespan.startup.complete',
            'lifespan.shutdown.failed' if fail_shutdown else 'lifespan.shutdown.complete']
        # Keep the SAME loop alive beyond the diagnostic interval. TestClient
        # closing its own loop would conceal an unretired callback.
        assert caplog.text.count('Owned shutdown snapshot') >= 2
        diagnostic = caplog.text
        await asyncio.sleep(0.15)
        assert caplog.text == diagnostic
    finally:
        if not serving.done():
            serving.cancel()
        await asyncio.gather(serving, return_exceptions=True)


@pytest.mark.asyncio
async def test_owned_shutdown_observer_reports_busy_original_sqlite_worker(tmp_path, caplog):
    """Observe the actual worker's native call without reading SQL or results."""
    import asyncio
    import threading
    import aiosqlite
    from tests.integration.mcp_permission_host import ObservedHost

    entered, release = threading.Event(), threading.Event()

    def original_work():
        entered.set()
        assert release.wait(5), 'Test did not release its original SQLite worker'
        return 1

    async with aiosqlite.connect(':memory:') as connection:
        await connection.create_function('owned_observation_only', 0, original_work)

        async def query():
            async with connection.execute('SELECT owned_observation_only()') as cursor:
                return await cursor.fetchone()

        original = asyncio.create_task(query())
        try:
            assert await asyncio.to_thread(entered.wait, 1), 'Original SQLite work never entered'
            ObservedHost(None, 'unused', tmp_path).record_shutdown_tasks()
            assert 'Owned shutdown SQLite worker:' in caplog.text
            assert 'function=Connection.execute' in caplog.text
            assert 'future_done=False future_cancelled=False' in caplog.text
            assert 'owned_observation_only' not in caplog.text
            assert not original.done()
        finally:
            release.set()
            result = await original
        assert result == (1,)
