"""A profile's ``stop_the_world`` settings (#4412 L5): nothing defaults.

Every required field unset is refused by name, as are unknown fields, an
unset or unknown strategy, and values a release could misread.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from kestrel_sovereign.features.deploy.lock import MAX_MUTATING_CALL
from kestrel_sovereign.features.deploy.models import (
    DeploymentProfile,
    DeployManagerError,
    DeployProviderType,
)
from kestrel_sovereign.features.deploy.release_config import (
    NO_RESTORE_POINT_FIRST_INSTALL,
    STOP_THE_WORLD,
    ReleaseConfigError,
    ReleaseSettings,
    refuse_release_strategy_deploy,
)

TABLE: dict[str, Any] = {
    "database": "/subscriptions/s/resourceGroups/rg/providers/Microsoft.DBforPostgreSQL/flexibleServers/db",
    "migrate_job": "frinz-migrate",
    "migrate_command": ["python", "-m", "frinz.container_entrypoint", "--migrate"],
    "first_install_migrate_command": [
        "python", "-m", "frinz.container_entrypoint", "--migrate", "--fresh-install",
    ],
    "migrate_env": {"FRINZ_ENV": "prod"},
    "migrate_timeout_seconds": 2400,
    "health_path": "/health",
    "health_json": {"status": "ok"},
    "health_attempts": 10,
    "health_timeout_seconds": 10,
    "drain_timeout_seconds": 300,
    "poll_interval_seconds": 5,
}
REQUIRED = (
    "database",
    "migrate_job",
    "migrate_command",
    "migrate_env",
    "migrate_timeout_seconds",
    "health_path",
    "health_attempts",
    "health_timeout_seconds",
    "drain_timeout_seconds",
    "poll_interval_seconds",
)


def _profile(table: Any = None, *, strategy: Any = STOP_THE_WORLD, **changes: Any) -> DeploymentProfile:
    return DeploymentProfile(
        provider=DeployProviderType.AZURE_CONTAINER_APPS,
        service_name="frinz-api",
        region="westus3",
        strategy=strategy,
        release=dict(TABLE) if table is None else table,
        **changes,
    )


def _settings(**changes: Any) -> ReleaseSettings:
    return ReleaseSettings.from_profile("prod", _profile({**TABLE, **changes}))


def test_a_full_table_reads_every_field():
    settings = _settings()
    assert settings.profile == "prod"
    assert settings.migrate_job == "frinz-migrate"
    assert settings.migrate_command == tuple(TABLE["migrate_command"])
    assert settings.first_install_migrate_command == tuple(TABLE["first_install_migrate_command"])
    assert settings.migrate_env == {"FRINZ_ENV": "prod"}
    assert settings.migrate_timeout == timedelta(seconds=2400)
    assert settings.health_timeout == timedelta(seconds=10)
    assert settings.drain_timeout == timedelta(seconds=300)
    assert settings.poll_interval == timedelta(seconds=5)
    assert settings.health_attempts == 10 and settings.health_path == "/health"
    assert settings.health_json == {"status": "ok"}
    assert settings.restore_point_declared


def test_the_optional_fields_may_be_left_out():
    table = {k: v for k, v in TABLE.items() if k not in ("first_install_migrate_command", "health_json")}
    settings = ReleaseSettings.from_profile("prod", _profile(table))
    assert settings.first_install_migrate_command is None and settings.health_json == {}


@pytest.mark.parametrize("field", REQUIRED)
def test_each_required_field_unset_is_refused_by_name(field):
    table = {k: v for k, v in TABLE.items() if k != field}
    with pytest.raises(ReleaseConfigError) as refused:
        ReleaseSettings.from_profile("prod", _profile(table))
    assert field in str(refused.value) and "nothing defaults" in str(refused.value)
    assert "[profiles.prod.release]" in str(refused.value)


def test_an_unknown_field_is_refused_by_name():
    with pytest.raises(ReleaseConfigError) as refused:
        ReleaseSettings.from_profile("prod", _profile({**TABLE, "migrate_timout_seconds": 5}))
    assert "migrate_timout_seconds" in str(refused.value)


def test_an_unset_strategy_is_refused():
    with pytest.raises(ReleaseConfigError) as refused:
        ReleaseSettings.from_profile("prod", _profile(strategy=None))
    assert "sets no strategy" in str(refused.value)


def test_an_unknown_strategy_is_refused_by_name():
    with pytest.raises(ReleaseConfigError) as refused:
        ReleaseSettings.from_profile("prod", _profile(strategy="rolling"))
    assert "'rolling'" in str(refused.value) and STOP_THE_WORLD in str(refused.value)


def test_a_release_that_is_not_a_table_is_refused():
    with pytest.raises(ReleaseConfigError):
        ReleaseSettings.from_profile("prod", _profile(["database"]))


@pytest.mark.parametrize(
    "field, value",
    [
        ("migrate_timeout_seconds", True),
        ("migrate_timeout_seconds", 0),
        ("migrate_timeout_seconds", "2400"),
        ("health_timeout_seconds", -1),
        ("drain_timeout_seconds", False),
        ("poll_interval_seconds", 0),
        ("health_attempts", 0),
        ("health_attempts", True),
        ("health_attempts", 2.5),
        ("health_path", "health"),
        ("health_path", 7),
        ("migrate_command", []),
        ("migrate_command", "python -m migrate"),
        ("migrate_command", ["python", ""]),
        ("first_install_migrate_command", []),
        ("migrate_env", {"A": 1}),
        ("migrate_env", ["A"]),
        ("migrate_env", {"PASSWORD": "${DB_PASSWORD}"}),
        ("health_json", {"status": ["ok"]}),
        ("health_json", "ok"),
        ("database", ""),
        ("database", " padded"),
        pytest.param("database", "x" * 1025, id="database-too-long"),
        ("database", 5),
        ("migrate_job", "Not A Job"),
        ("migrate_job", ""),
    ],
)
def test_a_value_a_release_could_misread_is_refused_by_field(field, value):
    with pytest.raises(ReleaseConfigError) as refused:
        _settings(**{field: value})
    assert field.removesuffix("_seconds") in str(refused.value)
    assert isinstance(refused.value, DeployManagerError)


def test_a_drain_one_mutating_call_cannot_finish_is_refused():
    with pytest.raises(ReleaseConfigError) as refused:
        _settings(drain_timeout_seconds=MAX_MUTATING_CALL.total_seconds())
    assert "drain_timeout_seconds" in str(refused.value)
    settings = _settings(drain_timeout_seconds=MAX_MUTATING_CALL.total_seconds() - 1)
    with pytest.raises(ReleaseConfigError):
        settings.check_bounds(timedelta(seconds=60))


def test_none_first_install_declares_no_restore_point():
    settings = _settings(database=NO_RESTORE_POINT_FIRST_INSTALL)
    assert not settings.restore_point_declared


def test_a_plain_deploy_of_a_strategy_profile_is_refused():
    with pytest.raises(ReleaseConfigError) as refused:
        refuse_release_strategy_deploy("prod", _profile())
    assert "kestrel deploy release prod --tag" in str(refused.value)
    with pytest.raises(ReleaseConfigError):
        refuse_release_strategy_deploy("prod", _profile(strategy=None))
    refuse_release_strategy_deploy("dev", _profile({}, strategy=None))
