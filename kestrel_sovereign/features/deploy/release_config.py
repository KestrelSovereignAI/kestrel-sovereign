"""How a profile releases with ``stop_the_world`` (#4412 L5).

A profile opts in with ``strategy = "stop_the_world"`` and says how its
release runs in a ``[profiles.<name>.release]`` table::

    [profiles.frinz-prod]
    strategy = "stop_the_world"

    [profiles.frinz-prod.release]
    database = "/subscriptions/<id>/resourceGroups/<rg>/providers/Microsoft.DBforPostgreSQL/flexibleServers/<name>"
    migrate_job = "frinz-migrate"
    migrate_command = ["python", "-m", "frinz.container_entrypoint", "--migrate"]
    first_install_migrate_command = ["python", "-m", "frinz.container_entrypoint", "--migrate", "--fresh-install"]
    migrate_env = { FRINZ_ENV = "prod" }
    migrate_timeout_seconds = 2400
    health_path = "/health"
    health_json = { status = "ok" }
    health_attempts = 10
    health_timeout_seconds = 10
    drain_timeout_seconds = 300
    poll_interval_seconds = 5

Every field except ``first_install_migrate_command`` and ``health_json`` is
required, and nothing defaults: each one is a choice whose wrong default
could migrate the wrong database, gate on the wrong page or cut a drain
short. An unset or unknown field is refused by name, as ``deploy_lock`` is.

``database`` is the restore point the release records before it changes
anything (rv-4412-1 Q3): the identifier of the database an operator would
restore, by point in time, if the release fails after its migration was
submitted. For Azure Database for PostgreSQL flexible server it is the
server's resource id. It is recorded, never acted on. The literal
``none:first_install`` declares there is nothing to restore, and is
accepted only by a release that finds the app on its first install.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Optional

from .contract import require_job_name
from .lock import MAX_MUTATING_CALL
from .models import DeployManagerError, DeploymentProfile

#: The one release strategy there is. Rolling releases stay out until a
#: reviewed old/new schema contract exists (rv-4412-1 item 6).
STOP_THE_WORLD = "stop_the_world"
#: The strategies a profile may name.
STRATEGIES = frozenset({STOP_THE_WORLD})
#: ``database`` when a first install has nothing to restore.
NO_RESTORE_POINT_FIRST_INSTALL = "none:first_install"

_REQUIRED = (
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
_OPTIONAL = ("first_install_migrate_command", "health_json")
_FIELDS = _REQUIRED + _OPTIONAL
_MAX_DATABASE = 1024


class ReleaseConfigError(DeployManagerError):
    """A profile's release settings are missing, unknown or invalid."""


def _table(profile_name: str) -> str:
    return f"[profiles.{profile_name}.release]"


def _command(where: str, value: object) -> tuple[str, ...]:
    if (
        not isinstance(value, (list, tuple))
        or not value
        or any(type(part) is not str or not part for part in value)
    ):
        raise ReleaseConfigError(f"{where} must be a non-empty list of non-empty strings")
    return tuple(value)


def _positive_seconds(where: str, value: object) -> timedelta:
    # ``bool`` is an ``int``: ``true`` is not a number of seconds.
    if type(value) not in (int, float) or value <= 0:
        raise ReleaseConfigError(f"{where} must be a positive number of seconds")
    return timedelta(seconds=value)


@dataclass(frozen=True)
class ReleaseSettings:
    """One profile's ``stop_the_world`` settings, checked when built."""

    profile: str
    database: str
    migrate_job: str
    migrate_command: tuple[str, ...]
    migrate_env: Mapping[str, str]
    migrate_timeout: timedelta
    health_path: str
    health_attempts: int
    health_timeout: timedelta
    drain_timeout: timedelta
    poll_interval: timedelta
    first_install_migrate_command: Optional[tuple[str, ...]] = None
    health_json: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        table = _table(self.profile)
        database = self.database
        if (
            type(database) is not str
            or not database
            or database != database.strip()
            or len(database) > _MAX_DATABASE
            or not database.isprintable()
        ):
            raise ReleaseConfigError(
                f"{table} database must name the database a failed release would be "
                f"restored from (or be {NO_RESTORE_POINT_FIRST_INSTALL!r}), as 1 to "
                f"{_MAX_DATABASE} printable characters"
            )
        try:
            require_job_name(self.migrate_job)
        except (DeployManagerError, TypeError) as error:
            raise ReleaseConfigError(f"{table} migrate_job: {error}") from error
        _command(f"{table} migrate_command", self.migrate_command)
        if self.first_install_migrate_command is not None:
            _command(f"{table} first_install_migrate_command", self.first_install_migrate_command)
        if not isinstance(self.migrate_env, Mapping):
            raise ReleaseConfigError(f"{table} migrate_env must be a table of strings")
        for key, value in self.migrate_env.items():
            if type(key) is not str or not key or type(value) is not str:
                raise ReleaseConfigError(f"{table} migrate_env must map names to strings")
            if "${" in value:
                raise ReleaseConfigError(
                    f"{table} migrate_env.{key} uses ${{...}}; release job values are "
                    "literal, and secrets come from the profile's [secrets]"
                )
        if type(self.health_path) is not str or not self.health_path.startswith("/"):
            raise ReleaseConfigError(f"{table} health_path must be a path starting with '/'")
        if type(self.health_attempts) is not int or self.health_attempts < 1:
            raise ReleaseConfigError(f"{table} health_attempts must be a positive integer")
        if not isinstance(self.health_json, Mapping):
            raise ReleaseConfigError(f"{table} health_json must be a table")
        for key, value in self.health_json.items():
            if type(key) is not str or type(value) not in (str, int, float, bool):
                raise ReleaseConfigError(
                    f"{table} health_json.{key} must be a string, number or boolean: the "
                    "value a top-level field of the health body must equal"
                )
        for name in ("migrate_timeout", "health_timeout", "drain_timeout", "poll_interval"):
            value = getattr(self, name)
            if type(value) is not timedelta or value <= timedelta(0):
                raise ReleaseConfigError(f"{table} {name} must be a positive duration")

    def check_bounds(self, max_mutating_call: timedelta) -> None:
        """Refuse a drain that one mutating call cannot finish.

        ``quiesce`` and ``rollback`` each wait up to ``drain_timeout`` inside
        one provider call, and every mutating call made under the deploy
        lock is bounded by ``max_mutating_call`` (L4, Q6).
        """
        if self.drain_timeout >= max_mutating_call:
            raise ReleaseConfigError(
                f"{_table(self.profile)} drain_timeout_seconds "
                f"({self.drain_timeout.total_seconds():g}) must be shorter than the longest "
                f"mutating call the release lock allows ({max_mutating_call.total_seconds():g} s)"
            )

    @property
    def restore_point_declared(self) -> bool:
        """Whether ``database`` names a database rather than ``none:first_install``."""
        return self.database != NO_RESTORE_POINT_FIRST_INSTALL

    @classmethod
    def from_profile(cls, profile_name: str, profile: DeploymentProfile) -> "ReleaseSettings":
        """Read the profile's strategy and release table, refusing a bad field by name."""
        table = _table(profile_name)
        strategy = profile.strategy
        if strategy is None:
            raise ReleaseConfigError(
                f"profile {profile_name!r} sets no strategy; a release needs "
                f'strategy = "{STOP_THE_WORLD}" and a {table} table '
                f"(`kestrel deploy {profile_name}` deploys a profile without one)"
            )
        if strategy not in STRATEGIES:
            raise ReleaseConfigError(
                f"profile {profile_name!r} strategy = {strategy!r} is not one of "
                f"{', '.join(sorted(STRATEGIES))}"
            )
        raw = profile.release
        if not isinstance(raw, Mapping):
            raise ReleaseConfigError(f"{table} must be a table, not {type(raw).__name__}")
        unknown = sorted(str(key) for key in raw if key not in _FIELDS)
        if unknown:
            raise ReleaseConfigError(
                f"{table} has unknown keys {', '.join(unknown)}; it takes {', '.join(_FIELDS)}"
            )
        missing = [key for key in _REQUIRED if key not in raw]
        if missing:
            raise ReleaseConfigError(
                f"{table} does not set {', '.join(missing)}, and nothing defaults"
            )
        first_install = raw.get("first_install_migrate_command")
        settings = cls(
            profile=profile_name,
            database=raw["database"],
            migrate_job=raw["migrate_job"],
            migrate_command=_command(f"{table} migrate_command", raw["migrate_command"]),
            migrate_env=dict(_mapping(f"{table} migrate_env", raw["migrate_env"])),
            migrate_timeout=_positive_seconds(
                f"{table} migrate_timeout_seconds", raw["migrate_timeout_seconds"]
            ),
            health_path=raw["health_path"],
            health_attempts=raw["health_attempts"],
            health_timeout=_positive_seconds(
                f"{table} health_timeout_seconds", raw["health_timeout_seconds"]
            ),
            drain_timeout=_positive_seconds(
                f"{table} drain_timeout_seconds", raw["drain_timeout_seconds"]
            ),
            poll_interval=_positive_seconds(
                f"{table} poll_interval_seconds", raw["poll_interval_seconds"]
            ),
            first_install_migrate_command=(
                None
                if first_install is None
                else _command(f"{table} first_install_migrate_command", first_install)
            ),
            health_json=dict(_mapping(f"{table} health_json", raw.get("health_json", {}))),
        )
        settings.check_bounds(MAX_MUTATING_CALL)
        return settings


def _mapping(where: str, value: object) -> Mapping[Any, Any]:
    if not isinstance(value, Mapping):
        raise ReleaseConfigError(f"{where} must be a table")
    return value


def refuse_release_strategy_deploy(profile_name: str, profile: DeploymentProfile) -> None:
    """Refuse ``kestrel deploy <profile>`` for a profile that releases by strategy.

    A plain deploy replaces the service without the lock, the migration or
    the gates the strategy runs under.
    """
    if profile.strategy is not None or profile.release:
        raise ReleaseConfigError(
            f"profile {profile_name!r} releases with strategy {profile.strategy!r}; "
            f"release it with `kestrel deploy release {profile_name} --tag <tag>`"
        )


__all__ = [
    "NO_RESTORE_POINT_FIRST_INSTALL",
    "STOP_THE_WORLD",
    "STRATEGIES",
    "ReleaseConfigError",
    "ReleaseSettings",
    "refuse_release_strategy_deploy",
]
