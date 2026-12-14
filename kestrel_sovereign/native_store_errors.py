"""Content-free native storage errors; importing them opens no store."""


class NativeStoreConflict(ValueError):
    """A native domain refusal, distinct from a failed database operation."""
