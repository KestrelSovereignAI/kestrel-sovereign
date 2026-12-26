"""
Base class for unified stores.

Provides common functionality for all stores using DatabaseBackend.
"""

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional

from kestrel_sovereign.execution_custody import is_execution_control_error
from kestrel_sovereign.native_store_errors import NativeStoreConflict as NativeStoreConflict
from kestrel_sovereign.storage.db.interface import DatabaseBackend, TransactionError
from kestrel_sovereign.storage.db.timestamp import TimestamptzParameter

logger = logging.getLogger(__name__)


class UnifiedStoreBase:
    """
    Base class for backend-agnostic stores.

    Provides:
    - Backend reference and type checking
    - SQL dialect helpers (timestamps, JSON, etc.)
    - Common patterns for row conversion
    """

    def __init__(self, backend: DatabaseBackend, *, owns_backend: bool = True):
        """
        Initialize store with database backend.

        Args:
            backend: DatabaseBackend instance (SQLite or PostgreSQL)
            owns_backend: Whether this store owns resource retirement. Host
                services borrowing primary storage must set this to False.
        """
        if not isinstance(owns_backend, bool):
            raise TypeError("Store backend ownership must be explicit boolean policy")
        self._backend = backend
        self._owns_backend = owns_backend

    @property
    def backend(self) -> DatabaseBackend:
        """Get the database backend."""
        return self._backend

    @property
    def is_postgres(self) -> bool:
        """Check if using PostgreSQL backend."""
        return self._backend.backend_type == "postgres"

    @property
    def is_sqlite(self) -> bool:
        """Check if using SQLite backend."""
        return self._backend.backend_type == "sqlite"

    @asynccontextmanager
    async def write_transaction(self):
        """Serialize a read/modify/write unit on the supported canonical backend."""
        if self.is_sqlite:
            transaction = self._backend.transaction(immediate=True)
        elif self.is_postgres:
            transaction = self._backend.transaction()
        else:
            raise ValueError("Native stores require a SQLite or PostgreSQL backend")
        try:
            async with transaction:
                yield
        except TransactionError as error:
            # Backends roll back before wrapping a body failure. Retain typed
            # domain refusals after that rollback, while preserving actual SQL,
            # commit, cleanup and custody failures as infrastructure failures.
            if isinstance(
                error.__cause__, NativeStoreConflict
            ) and not is_execution_control_error(error):
                raise error.__cause__
            raise

    # ==========================================================================
    # SQL Dialect Helpers
    # ==========================================================================

    def now_sql(self) -> str:
        """
        Get SQL expression for current timestamp.

        Returns:
            "NOW()" for PostgreSQL, "datetime('now')" for SQLite
        """
        if self.is_postgres:
            return "NOW()"
        return "datetime('now')"

    def now_default(self) -> str:
        """
        Get SQL DEFAULT clause for timestamp columns.

        Returns:
            "DEFAULT NOW()" for PostgreSQL, "DEFAULT (datetime('now'))" for SQLite
        """
        if self.is_postgres:
            return "DEFAULT NOW()"
        return "DEFAULT (datetime('now'))"

    def timestamp_type(self) -> str:
        """
        Get SQL type for timestamp columns.

        Returns:
            "TIMESTAMPTZ" for PostgreSQL, "TEXT" for SQLite
        """
        if self.is_postgres:
            return "TIMESTAMPTZ"
        return "TEXT"

    def json_type(self) -> str:
        """
        Get SQL type for JSON columns.

        Returns:
            "JSONB" for PostgreSQL, "TEXT" for SQLite
        """
        if self.is_postgres:
            return "JSONB"
        return "TEXT"

    def boolean_type(self) -> str:
        """
        Get SQL type for boolean columns.

        Returns:
            "BOOLEAN" for PostgreSQL, "INTEGER" for SQLite
        """
        if self.is_postgres:
            return "BOOLEAN"
        return "INTEGER"

    def float_type(self) -> str:
        """
        Get SQL type for double-precision floating-point columns.

        Returns:
            "DOUBLE PRECISION" for PostgreSQL, "REAL" for SQLite
            (SQLite's REAL is an 8-byte IEEE float)
        """
        if self.is_postgres:
            return "DOUBLE PRECISION"
        return "REAL"

    def integer_primary_key_type(self) -> str:
        """
        Get SQL type for an auto-generated integer primary key.

        Returns:
            "BIGSERIAL PRIMARY KEY" for PostgreSQL,
            "INTEGER PRIMARY KEY AUTOINCREMENT" for SQLite
        """
        if self.is_postgres:
            return "BIGSERIAL PRIMARY KEY"
        return "INTEGER PRIMARY KEY AUTOINCREMENT"

    def interval_days(self, days: int) -> str:
        """
        Get SQL expression for interval subtraction.

        Args:
            days: Number of days to subtract

        Returns:
            SQL expression for (now - days)
        """
        if self.is_postgres:
            return f"NOW() - INTERVAL '{days} days'"
        return f"datetime('now', '-{days} days')"

    async def add_column_if_missing(
        self, table: str, column: str, column_definition: str
    ) -> None:
        """Add a column idempotently across supported SQL backends."""
        if self.is_postgres:
            await self._backend.execute(
                f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {column_definition}"
            )
            return

        result = await self._backend.fetch_one(
            f"SELECT COUNT(*) FROM pragma_table_info('{table}') WHERE name=?",
            (column,),
        )
        if result and result[0] == 0:
            await self._backend.execute(
                f"ALTER TABLE {table} ADD COLUMN {column} {column_definition}"
            )

    # ==========================================================================
    # Value Conversion Helpers
    # ==========================================================================

    def to_bool_param(self, value: bool) -> Any:
        """
        Convert Python bool to database parameter.

        Args:
            value: Boolean value

        Returns:
            value for PostgreSQL, 1/0 for SQLite
        """
        if self.is_postgres:
            return value
        return 1 if value else 0

    def from_bool_field(self, value: Any) -> bool:
        """
        Convert database value to Python bool.

        Args:
            value: Database value (bool or int)

        Returns:
            Boolean value
        """
        return bool(value)

    def to_timestamp_param(self, dt: Optional[datetime]) -> Any:
        """
        Convert Python datetime to database parameter.

        Args:
            dt: Datetime value (or None)

        Returns:
            a typed TIMESTAMPTZ bind for PostgreSQL, ISO string for SQLite
        """
        if dt is None:
            return None
        if self.is_postgres:
            return TimestamptzParameter(dt)
        return dt.isoformat()

    def from_timestamp_field(self, value: Any) -> Optional[datetime]:
        """
        Convert database timestamp to Python datetime.

        Args:
            value: Database value (datetime or string)

        Returns:
            Datetime value (or None)
        """
        if value is None:
            return None
        if isinstance(value, datetime):
            return value
        # SQLite stores as ISO string
        return datetime.fromisoformat(value)

    def now_utc(self) -> datetime:
        """Get current UTC timestamp."""
        return datetime.now(timezone.utc)

    def now_utc_param(self) -> Any:
        """
        Get current UTC timestamp as database parameter.

        Returns:
            datetime for PostgreSQL, ISO string for SQLite
        """
        return self.to_timestamp_param(self.now_utc())

    # ==========================================================================
    # Lifecycle Methods
    # ==========================================================================

    async def close(self) -> None:
        """
        Close an owned backend; leave a borrowed host backend to its owner.

        Should be called when the store is no longer needed to prevent
        resource leaks from open database connections.

        The backend's close runs even when it reports no connection: a close
        that failed may have dropped the connection while its resources are
        still being released, and only the backend can say whether they now
        are (#3558).
        """
        if self._owns_backend:
            await self._backend.close()
