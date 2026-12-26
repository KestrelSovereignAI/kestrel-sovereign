"""
Pytest configuration and shared fixtures for Kestrel tests.

This module provides reusable fixtures for:
- Temporary directories and files with automatic cleanup
- Test database instances
- Mock agent environments
- Common test utilities
"""

from kestrel_sovereign.testing.native_shutdown_budget import shutdown_fixture_agent
import pytest

# The visual product run's body lives outside a test module, and the unit tier
# imports it too. Rewritten here, before anything imports it, so its asserts
# still explain a failure (custody.json records that reason) and survive -O.
pytest.register_assert_rewrite("tests.integration.visual_product_run")
import tempfile
import shutil
import os
import sys
import threading
import asyncio
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Generator

# First, before any package module is imported: allow every runtime-path
# resolver only the test's temporary roots and pin the registered runtime-path
# variables to a session root, so nothing frozen at import or resolved by a
# session fixture can name operator state (#3286).
from tests.shared import host_runtime_isolation as _host_runtime_isolation

_SESSION_ISOLATION_ROOT = _host_runtime_isolation.install_session_guard()

# Also before collection: a git child of any test, fixture or module import
# must find its repository from its working directory, never from a GIT_DIR
# the session was started with (#4376).
from tests.shared.git_environment import scrub_git_environment as _scrub_git_environment

_scrub_git_environment()

# Also before collection: no test may reach the operator's live host through
# the default host port, a signal to a process this session did not start, or
# a real `kestrel` child that sees none of its patches (#4605). The markers go
# into the environment here so every child inherits them; the child guard is
# installed in ``pytest_configure``.
from tests.shared import live_host_guard as _live_host_guard

_live_host_guard.install_session_markers()

# Native CI disables third-party pytest autoload. Bind the public factory at
# the repository root so every test tier receives the same real Agent fixture.
from kestrel_sovereign.testing.fixtures import (
    native_tool_effect_agent as native_tool_effect_agent,
)

# Import shared test infrastructure for resource cleanup
from tests.shared.pytest_cleanup_plugin import (
    pytest_configure as _cleanup_configure,
    pytest_keyboard_interrupt,  # noqa: F401 - exposed as a pytest hook
    pytest_collection_modifyitems as _cleanup_collection_modifyitems,
    resource_tracker,  # noqa: F401 - exposed as a pytest fixture
    cost_tracking,  # noqa: F401 - exposed as a pytest fixture
)
from tests.shared.resource_registry import registry
from tests.shared.hang_backstop import (
    configure as _hang_backstop_configure,
    pytest_configure_node,  # noqa: F401 - exposed as a pytest hook
    pytest_enter_pdb,  # noqa: F401 - exposed as a pytest hook
    pytest_exception_interact,  # noqa: F401 - exposed as a pytest hook
    pytest_handlecrashitem,  # noqa: F401 - exposed as a pytest hook
    pytest_runtest_protocol,  # noqa: F401 - exposed as a pytest hook
)
from tests.shared.stall_sampler import register as _register_stall_sampler
from tests.shared.node_id_length import (
    pytest_xdist_node_collection_finished,  # noqa: F401 - exposed as a pytest hook
    refuse_overlong_node_ids,
)
from tests.shared.environment_guard import (
    register as _register_environment_guard,
    unset_environment,
)
from tests.shared.session_retention import register as _register_session_retention
from kestrel_sovereign import paths
from tests.shared.host_runtime_isolation import (
    ISOLATION_DIRNAME,
    OWNS_HOST_PATHS_MARKER,
    PROJECT_HOME_DIRNAME,
    REFUSAL_RECORDER,
    allow_storage_roots,
    isolate_host_runtime_paths,
    refusal_failure_message,
)
from tests.shared.postgres_requirement import (
    check_session as _check_postgres_requirement,
    fail_skipped_postgres_case as _fail_skipped_postgres_case,
    mark_native_postgres_cases as _mark_native_postgres_cases,
)
from tests.shared.postgres_worker_isolation import (
    isolate_xdist_worker as _isolate_xdist_worker,
    release_worker_database as _release_worker_database,
)
from tests.utils.postgres_schema import postgres_test_url

# Import feedback bridge for test-to-reflection integration
from tests.utils.feedback_bridge import (
    pytest_addoption as _feedback_addoption,
    pytest_configure as _feedback_configure,
)

FORCED_EXIT_GRACE_SECONDS = 10.0
_WORKER_DATABASE_KEY = pytest.StashKey()


@pytest.fixture
def isolated_process_rate_limiter():
    """Give an opted-in HTTP test its own process-global SlowAPI bucket."""

    from kestrel_sovereign.rate_limit import limiter

    limiter.reset()
    yield
    limiter.reset()


def _force_exit_after_plugin_teardown(exitstatus: int) -> None:
    """Kill a pytest process only if orphaned threads outlive plugin teardown.

    This watchdog is deliberately daemonized and delayed.  In particular,
    pytest-cov and xdist must be allowed to save and exchange their SQLite
    coverage data before a stuck non-daemon application thread is allowed to
    terminate the process.
    """
    time.sleep(FORCED_EXIT_GRACE_SECONDS)
    print(
        f"\n[CLEANUP] Force exiting after plugin-teardown grace period "
        f"(exit code: {exitstatus})",
        file=sys.stderr,
    )
    sys.stderr.flush()
    sys.stdout.flush()
    os._exit(exitstatus)


def _arm_forced_exit_watchdog(exitstatus: int) -> None:
    """Arm the delayed process-exit guard without blocking pytest hooks."""
    watchdog = threading.Thread(
        target=_force_exit_after_plugin_teardown,
        args=(int(exitstatus),),
        name="pytest-force-exit-watchdog",
        daemon=True,
    )
    watchdog.start()


def pytest_addoption(parser):
    """Add command-line options from all plugins."""
    _feedback_addoption(parser)
    # Add --run-load and --run-cloud options
    parser.addoption(
        "--run-load",
        action="store_true",
        default=False,
        help="Run load/stress tests (skipped by default)"
    )
    parser.addoption(
        "--run-cloud",
        action="store_true",
        default=False,
        help="Run tests that require cloud resources (RunPod, etc.)"
    )


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Skip cloud_resource tests unless --run-cloud is provided; refuse overlong IDs."""
    _mark_native_postgres_cases(items)
    _cleanup_collection_modifyitems(config, items)
    refuse_overlong_node_ids(items)


def _require_pytest_asyncio(config) -> None:
    """Refuse to start a run that cannot execute the suite's async tests.

    ``asyncio_mode = "auto"`` and the async fixtures assume pytest-asyncio.
    Without it, ``PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`` and no ``-p asyncio``,
    the run passed every sync test and stopped at the first async fixture,
    reading as a gate result over the files it never reached.

    Raises:
        pytest.UsageError: pytest-asyncio is not installed or not registered.
    """
    try:
        import pytest_asyncio.plugin
    except ImportError:
        pass
    else:
        if config.pluginmanager.is_registered(pytest_asyncio.plugin):
            return
    hint = (
        " PYTEST_DISABLE_PLUGIN_AUTOLOAD is set, so name the plugins the run "
        "needs: -p asyncio -p anyio (and -p xdist for -n)."
        if os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD")
        else ""
    )
    raise pytest.UsageError(
        "The Kestrel test suite requires the pytest-asyncio plugin, which is "
        f"not loaded.{hint}"
    )


def pytest_configure(config):
    """Configure pytest with all plugins and load .env for skipif conditions."""
    _require_pytest_asyncio(config)
    _hang_backstop_configure(config)
    # Opt-in, off unless KESTREL_TEST_STALL_DIAGNOSTICS_DIR is set (#4321).
    _register_stall_sampler(config)
    # A plugin, not a fixture defined here: a plugin's autouse fixture is set
    # up before this conftest's, several of which use monkeypatch, so the
    # guard sees every monkeypatch undone before it compares (#3671).
    _register_environment_guard(config)
    # What finished tests would otherwise keep alive until the session ends,
    # making every full garbage collection longer (#4355).
    _register_session_retention(config)
    REFUSAL_RECORDER.install()
    _live_host_guard.register(config)
    # The allow-list's third root: an explicit --basetemp may lie outside the
    # system temporary directory, and every tmp_path lives below it.
    basetemp = config.option.basetemp
    if basetemp:
        allow_storage_roots((Path(os.path.abspath(basetemp)),))
    # Load .env EARLY so that skipif decorators (evaluated at collection time)
    # can see API keys like ANTHROPIC_API_KEY, OPENAI_API_KEY, etc. The
    # runtime-path variables are already pinned, so it cannot restore them.
    try:
        from dotenv import load_dotenv
        # Try project root (relative to this conftest)
        env_file = Path(__file__).resolve().parent.parent / ".env"
        if not env_file.exists():
            # In git worktrees, .env stays in the main repo — find it via git
            import subprocess
            result = subprocess.run(
                ["git", "rev-parse", "--git-common-dir"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                git_common = Path(result.stdout.strip())
                env_file = git_common.parent / ".env"
        if env_file.exists():
            load_dotenv(env_file)
    except (ImportError, Exception):
        pass

    _cleanup_configure(config)
    _feedback_configure(config)
    # After .env: a local .env may supply TEST_POSTGRES_URL.
    _check_postgres_requirement()
    # After the check: it must see the URL the job supplied (#3383).
    config.stash[_WORKER_DATABASE_KEY] = _isolate_xdist_worker()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Fail, rather than skip, a PostgreSQL case in a job that provides one."""
    outcome = yield
    _fail_skipped_postgres_case(item, outcome.get_result())


def pytest_unconfigure(config):
    """Release this process's per-session test resources.

    One hook: pytest keeps only the last module-level definition, so the
    PostgreSQL worker database (#3383) and the host-isolation root (#3286)
    must be released here together.
    """
    try:
        _release_worker_database(config.stash.get(_WORKER_DATABASE_KEY, None))
    finally:
        if _SESSION_ISOLATION_ROOT is not None:
            shutil.rmtree(_SESSION_ISOLATION_ROOT, ignore_errors=True)


def pytest_sessionfinish(session, exitstatus):
    """
    Combined hook for resource cleanup and debug output.

    Cleans up any tracked resources (subprocesses, docker containers, etc)
    and reports on any remaining threads/tasks that might cause hangs.

    After all tests have completed, if orphaned aiosqlite threads remain,
    we force exit to prevent CI from hanging.
    """
    from tests.shared.cost_tracker import cost_tracker

    # 1. Clean up any tracked resources first
    registry.cleanup_all()

    # 2. Print cost report if any cloud resources were used
    if cost_tracker.total_cost > 0:
        print(cost_tracker.report())
        cost_tracker.save_report()

    # 3. Shutdown default ThreadPoolExecutor used by asyncio.to_thread
    # This is critical - asyncio.to_thread uses a global executor that creates
    # non-daemon threads, which prevent Python from exiting
    try:
        # Get the default executor from any existing loop
        loop = None
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            pass

        if loop and hasattr(loop, '_default_executor') and loop._default_executor:
            print("\n[CLEANUP] Shutting down asyncio default executor...", file=sys.stderr)
            loop._default_executor.shutdown(wait=False, cancel_futures=True)
            loop._default_executor = None
    except Exception as e:
        print(f"\n[CLEANUP] Error shutting down executor: {e}", file=sys.stderr)

    # 4. Stop aiosqlite threads by sending them the stop sentinel
    # aiosqlite.Connection objects ARE threads (they extend Thread)
    # We can stop them by putting the _STOP_RUNNING_SENTINEL on their queue
    active_threads = threading.enumerate()
    aiosqlite_threads = []
    for t in active_threads:
        if t.name == "MainThread" or t.daemon:
            continue
        # Check if this is an aiosqlite Connection thread
        if type(t).__module__ == 'aiosqlite.core' and type(t).__name__ == 'Connection':
            aiosqlite_threads.append(t)

    if aiosqlite_threads:
        print(f"\n[CLEANUP] Found {len(aiosqlite_threads)} orphaned aiosqlite threads, stopping them...", file=sys.stderr)
        from aiosqlite.core import _STOP_RUNNING_SENTINEL
        for conn_thread in aiosqlite_threads:
            try:
                # Send stop sentinel to the thread's queue
                if hasattr(conn_thread, '_tx'):
                    conn_thread._tx.put_nowait(_STOP_RUNNING_SENTINEL)
            except Exception as e:
                print(f"  [CLEANUP] Error stopping thread {conn_thread.name}: {e}", file=sys.stderr)

        # Give threads time to process the stop sentinel
        for t in aiosqlite_threads:
            t.join(timeout=1.0)

    # 5. Final check for any remaining non-daemon threads
    active_threads = threading.enumerate()
    non_daemon_threads = [t for t in active_threads
                         if t.name != "MainThread" and not t.daemon and t.is_alive()]

    if non_daemon_threads:
        print(f"\n[CLEANUP] {len(non_daemon_threads)} non-daemon threads still alive:", file=sys.stderr)
        for t in non_daemon_threads[:5]:
            print(f"  - {t.name} ({type(t).__module__}.{type(t).__name__})", file=sys.stderr)

        # A direct os._exit() here corrupts pytest-cov/xdist finalization:
        # worker output and the SQLite coverage files are still consumed by
        # plugins after this hook.  A daemon watchdog preserves the anti-hang
        # behavior while giving every pytest teardown hook time to finish.
        print(
            f"\n[CLEANUP] Arming {FORCED_EXIT_GRACE_SECONDS:g}s forced-exit "
            "watchdog so pytest plugins can finish",
            file=sys.stderr,
        )
        _arm_forced_exit_watchdog(exitstatus)


# =============================================================================
# Session-scoped fixtures (shared across all tests)
# =============================================================================

@pytest.fixture(scope="session", autouse=True)
def setup_test_config():
    """Ensure tests have a usable kestrel.toml.

    LLMService reads ``[llm]`` from ``kestrel.toml`` directly (#940). If a
    fresh checkout has only ``kestrel.toml.example``, materialise it so the
    full discovery path works in unit tests without each test fixture
    having to seed the file."""
    config_dir = Path(__file__).parent.parent
    target = config_dir / "kestrel.toml"
    if target.exists():
        return
    example = config_dir / "kestrel.toml.example"
    if example.exists():
        target.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")


@pytest.fixture(autouse=True)
def _fail_on_swallowed_storage_path_refusal():
    """Fail a test whose resolver refusal was swallowed on its way up."""
    REFUSAL_RECORDER.drain()
    yield
    refusals = REFUSAL_RECORDER.drain()
    if refusals:
        pytest.fail(refusal_failure_message(refusals), pytrace=False)


@pytest.fixture
def storage_path_refusals():
    """For a test that provokes refusals on purpose: they are its to inspect."""
    yield REFUSAL_RECORDER
    REFUSAL_RECORDER.drain()


@pytest.fixture(autouse=True)
def _isolate_host_runtime_paths(request, tmp_path_factory, monkeypatch):
    """Give every test its own host-runtime and agent-data roots (#3286).

    Yields the temporary root, or ``None`` for a test marked
    ``owns_host_paths``, which redirects the roots itself. The resolver guard
    applies either way.
    """
    if request.node.get_closest_marker(OWNS_HOST_PATHS_MARKER):
        # A clean slate rather than the session pins: the test resolves the
        # defaults itself, and the guard refuses any that name operator state.
        for name in paths.RUNTIME_PATH_ENV_NAMES:
            monkeypatch.delenv(name, raising=False)
        paths.reset_cache()
        yield None
        return

    root = tmp_path_factory.mktemp(ISOLATION_DIRNAME)
    isolate_host_runtime_paths(root, monkeypatch)
    try:
        yield root
    finally:
        paths.reset_cache()


@pytest.fixture(autouse=True)
def _seed_isolated_project_config(_isolate_host_runtime_paths, setup_test_config):
    """Give the isolated project home the checkout's ``kestrel.toml``.

    Before #3286 every tier but unit resolved ``project_dir()`` to the
    checkout, and its LLM routes come from that ``kestrel.toml``. The unit tier
    overrides this fixture: it starts from an empty project.
    """
    if _isolate_host_runtime_paths is None:
        return
    source = Path(__file__).parent.parent / "kestrel.toml"
    if source.exists():
        shutil.copyfile(
            source,
            _isolate_host_runtime_paths / PROJECT_HOME_DIRNAME / "kestrel.toml",
        )


@pytest.fixture
def host_runtime_isolation_root(_isolate_host_runtime_paths):
    """The temporary root this test's host-runtime paths were redirected into.

    Requesting it is how a test asserts *where* a resolved path landed without
    reconstructing the layout from the environment.
    """
    if _isolate_host_runtime_paths is None:
        pytest.fail(
            f"host-runtime isolation is off under the "
            f"{OWNS_HOST_PATHS_MARKER!r} opt-out, so there is no isolation "
            f"root; drop the marker or resolve the path yourself."
        )
    return _isolate_host_runtime_paths


@pytest.fixture(autouse=True)
def _isolate_decision_check_env(monkeypatch):
    """Strip operator decision-check settings from every test (#3527).

    The continuation check reads ``KESTREL_CONTINUATION_CHECK`` when it runs,
    so a host ``.env`` that enables it would send every repair-path test's
    ``MagicMock`` service through ``decide``. Tests that exercise a check
    opt in with ``monkeypatch.setenv``.
    """
    for var in (
        "KESTREL_CONTINUATION_CHECK",
        "KESTREL_CONTINUATION_CHECK_DECISION_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _update_continuation_in_process(monkeypatch):
    """Run ``kestrel update``'s fresh-interpreter continuation in this process (#3702).

    The real continuation starts ``kestrel update`` in a child, which no
    monkeypatch reaches. On 2026-10-19 the first run of this change's unit
    tests did exactly that: the child ran the real restart, and its orphan
    reaping killed the operator's host on :8888. In-process, the continuation
    keeps every seam a test patched and still round-trips its argv through the
    real parser. A test of the spawn itself patches this attribute back, and
    is marked ``spawns_kestrel_cli`` (``tests/shared/live_host_guard.py``).
    """
    from kestrel_sovereign import cli

    def continue_in_process(argv):
        args = cli.build_parser().parse_args(argv)
        assert args.command == "update", argv
        return cli.cmd_update(args)

    monkeypatch.setattr(cli, "_run_update_continuation", continue_in_process)


@pytest.fixture(autouse=True)
def _isolate_otel_export_env(monkeypatch):
    """Strip live OTLP export env from every test and reset the tracer cache.

    An ``OTEL_EXPORTER_OTLP_ENDPOINT`` can reach ``pytest`` from whatever
    launched it: a shell, a ``.env``, a launcher's config, or a host whose
    environment a Talon run inherits for its verification gates. Kestrel no
    longer sets one itself (#4668), but an inherited one is still live.
    Without this fixture, any test that drives the LLM span chokepoint —
    directly via ``telemetry.llm_span`` or indirectly through
    ``LLMService.get_response`` — would lazily build a real ``OTLPSpanExporter``
    and ship zero-duration ``llm.get_response``/``llm.generate*`` spans to the
    live Phoenix ``default`` project (issue #2704, the sovereign twin of
    talon#82).

    Stripping the endpoint (and the project override) and resetting the cached
    tracers makes every test re-evaluate enablement from a clean slate: tracing
    is off by default. Tests that need an enabled tracer opt in explicitly with a
    fake/in-memory exporter — never a network one.
    """
    from kestrel_sovereign import telemetry

    for var in (
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "KESTREL_OTEL_PROJECT",
    ):
        monkeypatch.delenv(var, raising=False)
    telemetry._reset_tracer_for_tests()
    yield
    # Drop any tracer a test built via an opt-in seam so it never leaks into the
    # next test's enablement check.
    telemetry._reset_tracer_for_tests()


@pytest.fixture(autouse=True)
def _isolate_shared_model_cache():
    """Reset the process-wide model-discovery cache around every test.

    ``SharedModelCache`` is a module-level singleton shared across all
    ``LLMService`` instances and persists across tests within an xdist worker.
    Tests that warm it (real discovery, ``.set(...)``) would otherwise leak a
    vendor catalog into unrelated tests, silently flipping cache-sensitive
    assertions — model availability (``_model_available_for_route``) and vision
    capability (``_apply_eager_vision``) — based purely on xdist worker
    assignment. The teardown reset guarantees each test ends with a cold cache,
    so the next test is order-independent regardless of what ran before it.

    ``clear()`` alone is not a reset: it carries the discovery failures the
    cache reported into the invalidated snapshot (#3197). So each side clears
    the singleton (which also cancels a refresh a test left running) and then
    drops it, and the next ``get_shared_model_cache()`` builds a new one. The
    singleton is read directly: a test may still have the accessor patched.
    """
    from kestrel_sovereign.llm import model_cache

    def _reset() -> None:
        if model_cache._shared_cache is not None:
            model_cache._shared_cache.clear()
        model_cache._shared_cache = None

    _reset()
    yield
    _reset()


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).parent.parent


@pytest.fixture
async def sqlite_database_factory():
    """Create real SQLite databases and close every connection after the test."""
    async with AsyncExitStack() as database_stack:

        async def create(db_path):
            from kestrel_sovereign.storage.async_database import AsyncDatabase

            database = await AsyncDatabase.sqlite(str(db_path))
            database_stack.push_async_callback(database.close)
            return database

        yield create


@pytest.fixture(scope="session")
def post_ceremony_template(tmp_path_factory):
    """Build the real archival ceremony once per pytest worker."""
    from tests.shared.rotation_ceremony import (
        TEST_DATA_KEY,
        build_post_ceremony_template,
    )

    template_dir = tmp_path_factory.mktemp("post_ceremony_template")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KESTREL_DATA_KEY", TEST_DATA_KEY)
        return build_post_ceremony_template(template_dir)


@pytest.fixture
def post_ceremony_material(tmp_path, monkeypatch, post_ceremony_template):
    """Copy canonical ceremony files into an isolated per-test directory."""
    from tests.shared.rotation_ceremony import TEST_DATA_KEY

    monkeypatch.setenv("KESTREL_DATA_KEY", TEST_DATA_KEY)
    return post_ceremony_template.clone_into(tmp_path)


# =============================================================================
# Temporary directory fixtures with automatic cleanup
# =============================================================================

@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """
    Create a temporary directory for test files.
    
    Automatically cleans up after the test completes.
    
    Usage:
        def test_something(temp_dir):
            test_file = temp_dir / "test.txt"
            test_file.write_text("hello")
            assert test_file.exists()
        # temp_dir is automatically deleted after test
    """
    with tempfile.TemporaryDirectory(prefix="kestrel_test_") as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def temp_file() -> Generator[Path, None, None]:
    """
    Create a temporary file for testing.
    
    Returns a Path to a temporary file that is automatically deleted.
    
    Usage:
        def test_file_ops(temp_file):
            temp_file.write_text("test data")
            assert temp_file.read_text() == "test data"
    """
    with tempfile.NamedTemporaryFile(
        prefix="kestrel_test_",
        suffix=".tmp",
        delete=False
    ) as f:
        temp_path = Path(f.name)
    
    yield temp_path
    
    # Cleanup
    if temp_path.exists():
        temp_path.unlink()


@pytest.fixture
def temp_db(temp_dir: Path) -> Generator[Path, None, None]:
    """
    Create a temporary SQLite database file.
    
    Usage:
        def test_storage(temp_db):
            storage = Storage(db_path=str(temp_db))
            # ... test with storage
        # Database file is automatically cleaned up
    """
    db_path = temp_dir / "test.db"
    yield db_path
    # Cleanup handled by temp_dir fixture


# =============================================================================
# Agent environment fixtures
# =============================================================================

@pytest.fixture
def agent_data_dir(temp_dir: Path) -> Generator[Path, None, None]:
    """
    Create a temporary agent data directory with proper structure.
    
    Creates the directory structure expected by Kestrel agents.
    
    Usage:
        def test_agent(agent_data_dir):
            # agent_data_dir is a clean directory for agent files
            agent = create_agent(data_dir=agent_data_dir)
    """
    # Create subdirectories that agents expect
    (temp_dir / "keys").mkdir(exist_ok=True)
    (temp_dir / "files").mkdir(exist_ok=True)
    
    yield temp_dir


@pytest.fixture
def mock_agent_env(agent_data_dir: Path, monkeypatch) -> Generator[Path, None, None]:
    """
    Set up a complete mock agent environment.
    
    Patches storage.get_default_agent_data_dir to return the temp directory
    and optionally sets up other environment variables.
    
    Usage:
        def test_with_mock_env(mock_agent_env):
            # Storage and other components will use mock_agent_env
            from kestrel_sovereign.storage import get_default_agent_data_dir
            assert get_default_agent_data_dir() == str(mock_agent_env)
    """
    import kestrel_sovereign.storage as storage
    monkeypatch.setattr(storage, "get_default_agent_data_dir", lambda: str(agent_data_dir))
    
    yield agent_data_dir


# =============================================================================
# Test data fixtures
# =============================================================================

@pytest.fixture
def sample_text_file(temp_dir: Path) -> Generator[Path, None, None]:
    """
    Create a sample text file for testing.
    
    Usage:
        def test_file_processing(sample_text_file):
            content = sample_text_file.read_text()
            assert "sample" in content
    """
    file_path = temp_dir / "sample.txt"
    file_path.write_text("This is sample text for testing.\nLine 2.\nLine 3.")
    yield file_path


@pytest.fixture
def sample_json_file(temp_dir: Path) -> Generator[Path, None, None]:
    """
    Create a sample JSON file for testing.
    """
    import json
    file_path = temp_dir / "sample.json"
    file_path.write_text(json.dumps({
        "name": "test",
        "value": 42,
        "items": ["a", "b", "c"]
    }, indent=2))
    yield file_path


# =============================================================================
# Configuration fixtures
# =============================================================================

@pytest.fixture
def test_master_key() -> str:
    """
    Provide a test master key for encryption tests.
    
    This is a known key for testing only - never use in production.
    """
    return "test-master-key-for-encryption-32chars!"


@pytest.fixture
def env_with_master_key(test_master_key: str, monkeypatch) -> Generator[str, None, None]:
    """
    Set KESTREL_DATA_KEY environment variable for tests.

    Usage:
        def test_encryption(env_with_master_key):
            # KESTREL_DATA_KEY is now set
            storage = SecureKeyStorage()
            # ... test encryption
    """
    monkeypatch.setenv("KESTREL_DATA_KEY", test_master_key)
    yield test_master_key


@pytest.fixture(autouse=True)
def _born_hybrid_inception_env(monkeypatch):
    """#2397: default inception mints born-hybrid did:web identities,
    which require a DID domain and encrypted key storage — both fail
    loud when missing. Provide suite-wide test values so any test that
    mints an agent exercises the real default path.

    Tests that assert the fail-loud contracts delenv these themselves
    (monkeypatch runs after this fixture, so per-test overrides win);
    tests about the classical path pass identity_method="did:pkh".
    """
    monkeypatch.setenv("KESTREL_DID_WEB_DOMAIN", "agents.kestrel-sovereign.test")
    monkeypatch.setenv("KESTREL_DATA_KEY", "test-master-key-for-encryption-32chars!")


@pytest.fixture(autouse=True)
def _unset_a2a_transport_key(monkeypatch):
    """Start every test without an A2A transport key, and drop the one it makes (#3671).

    ``ensure_a2a_transport_key`` publishes the fleet transport key in
    ``os.environ`` whenever a peers feature, the server or the process manager
    starts, so every test that boots an agent writes it. Before this, the
    first such test in a worker left its key for the rest, and a later test
    took the exported-key path or the generated-key path depending on what
    ran before it. Each test now takes the path a fresh process takes; one
    that needs a key sets it with ``monkeypatch.setenv``.
    """
    from kestrel_sovereign.a2a.transport_auth import A2A_TRANSPORT_KEY_ENV

    unset_environment(monkeypatch, A2A_TRANSPORT_KEY_ENV)


@pytest.fixture(autouse=True)
def _unset_ask_api_key(monkeypatch):
    """Start every test without a delegated ask key, and drop the blank it makes (#4613).

    ``kestrel``'s ``main`` blanks ``KESTREL_ASK_API_KEY`` for every command but
    ``ask``, so every test that dispatches a command writes it. A scaffolding
    session that runs the suite with its own key exported would otherwise
    change what ``kestrel ask`` tests send. A test that needs a key sets it
    with ``monkeypatch.setenv``.
    """
    from kestrel_sovereign.auth import ASK_API_KEY_ENV

    unset_environment(monkeypatch, ASK_API_KEY_ENV)


# =============================================================================
# Async fixtures
# =============================================================================

@pytest.fixture
def anyio_backend():
    """Configure anyio to use asyncio backend."""
    return "asyncio"


@pytest.fixture
async def async_llm_service():
    """
    Create an LLMService instance that is properly closed after the test.

    This prevents "Event loop is closed" errors during test teardown.

    Usage:
        @pytest.mark.asyncio
        async def test_llm(async_llm_service):
            response = await async_llm_service.get_response(...)
        # Service is automatically closed after test
    """
    from kestrel_sovereign.llm.service import LLMService
    service = LLMService()
    yield service
    await service.close()


@pytest.fixture
async def async_kestrel_agent(temp_dir: Path, monkeypatch):
    """
    Create a KestrelAgent instance that is properly shutdown after the test.

    This prevents "Event loop is closed" errors from unclosed HTTP clients.

    IMPORTANT: This fixture sets KESTREL_DATA_KEY to enable encryption at rest,
    which is required for Data Sanctity (Article I) compliance.

    Usage:
        @pytest.mark.asyncio
        async def test_agent(async_kestrel_agent):
            response = await async_kestrel_agent.process_input("hello")
        # Agent is automatically shutdown after test
    """
    from kestrel_sovereign.llm.service import LLMService
    from kestrel_sovereign.kestrel_agent import KestrelAgent
    from kestrel_sovereign.inception_service import create_kestrel_identity_async

    # Enable encryption at rest - required for Data Sanctity (Article I) compliance
    # This key is for testing only - never use in production
    test_encryption_key = "test-master-key-for-encryption-32chars!"
    monkeypatch.setenv("KESTREL_DATA_KEY", test_encryption_key)

    # Prevent real OpenRouter key creation during tests - keys leak and cost money
    monkeypatch.delenv("OPENROUTER_MANAGEMENT_API_KEY", raising=False)

    # Create through the real genesis boundary with deterministic test
    # provenance. Test agents must not bypass or depend on a developer's live
    # provider configuration (#2470).
    async def deterministic_genesis_auditor(_prompt):
        return {
            "risk_level": 1,
            "reasoning": "Deterministic shared test-fixture auditor.",
        }

    credentials = await create_kestrel_identity_async(
        str(temp_dir),
        genesis_auditor=deterministic_genesis_auditor,
        genesis_audit_provenance="test:async_kestrel_agent_fixture",
    )

    # Initialize storage and agent
    db_files = list(temp_dir.glob("*.db"))
    db_path = str(db_files[0]) if db_files else str(temp_dir / "test.db")

    llm_service = LLMService()

    # Use new KestrelAgent API: storage_path instead of storage object
    agent = KestrelAgent(
        # Identity readiness now verifies that configured and on-disk DIDs
        # match. Use the DID this fixture actually minted instead of a legacy
        # placeholder that only stayed hidden while credentialed tests skipped.
        did=credentials.agent_did,
        storage_path=db_path,
        llm_service=llm_service
    )
    await agent.initialize()

    yield agent

    # Cleanup both agent and llm_service
    await shutdown_fixture_agent(agent)
    await llm_service.close()


# =============================================================================
# Cleanup utilities
# =============================================================================

def safe_cleanup(path: Path) -> None:
    """
    Safely clean up a path (file or directory).

    Ignores errors if path doesn't exist.
    """
    try:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.is_file():
            path.unlink()
    except (OSError, FileNotFoundError):
        pass


# =============================================================================
# Dual-Backend Testing Fixtures (SQLite + PostgreSQL)
# =============================================================================

@pytest.fixture(params=["sqlite", "postgres"])
async def db_backend(request, tmp_path):
    """
    Parametrized fixture for testing against both database backends.

    Tests using this fixture run twice: once with SQLite, once with PostgreSQL.
    PostgreSQL tests are skipped if the database is not available.

    Usage:
        @pytest.mark.asyncio
        @pytest.mark.dual_backend
        async def test_storage_operation(db_backend):
            await db_backend.execute("CREATE TABLE test (id INTEGER)")
            # This test runs against both SQLite and PostgreSQL
    """
    from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

    if request.param == "sqlite":
        backend = SQLiteBackend(str(tmp_path / "test.db"))
        await backend.connect()
        yield backend
        await backend.close()
    else:
        # PostgreSQL requires the database to be running
        try:
            from kestrel_sovereign.storage.db.postgres import PostgresBackend
        except ImportError:
            pytest.skip("PostgresBackend not available")
            return

        postgres_url = postgres_test_url()
        if not postgres_url:
            pytest.skip(
                "TEST_POSTGRES_URL, KESTREL_DATABASE_URL, or DATABASE_URL required for PostgreSQL tests.\n"
                "Example: export TEST_POSTGRES_URL='postgresql://user:pass@localhost:5433/kestrel_test'"
            )
            return

        try:
            backend = PostgresBackend(postgres_url)
            await backend.connect()
        except Exception as e:
            pytest.skip(f"PostgreSQL not available: {e}")
            return

        try:
            yield backend
        finally:
            await backend.close()


@pytest.fixture
async def sqlite_backend(tmp_path):
    """
    SQLite-only fixture for tests that don't need dual-backend testing.

    Use this when a test specifically targets SQLite behavior or when
    PostgreSQL testing is not needed.

    Usage:
        @pytest.mark.asyncio
        async def test_sqlite_specific(sqlite_backend):
            # This test only runs against SQLite
            await sqlite_backend.execute("...")
    """
    from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

    backend = SQLiteBackend(str(tmp_path / "test.db"))
    await backend.connect()
    yield backend
    await backend.close()
