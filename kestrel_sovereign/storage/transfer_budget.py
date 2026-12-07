"""How long a snapshot transfer may take, for every tier that moves one.

One rule sizes a transfer's time to its payload (#3189), and one interval
ends a download that has stopped sending bytes (#4368). The Lighthouse
gateway and the GCS target both read them here, so no tier carries a
second rule.
"""

#: Payload per second of patience a transfer is granted, in either
#: direction. A rate of patience, not a link speed: the budget for a payload
#: is ``max(floor, size / this)``, so a small request keeps its floor and a
#: 1.2 GB snapshot gets ~2300 s (#3189). Restores measured on 2026-12-03 ran
#: well above it: 1.97 GB from GCS in 24 s, 2.42 GB in 281 s, and 1.98 GB
#: from Lighthouse in 735 s.
TRANSFER_FLOOR_BYTES_PER_SECOND = 512 * 1024

#: Once a snapshot download's body has started, the longest it may go
#: without another byte before it is abandoned as stalled (#4368). The wait
#: for the first byte is not held to it: the Lighthouse gateway assembles the
#: whole object before it sends any, and that wait grows with the payload.
SNAPSHOT_DOWNLOAD_STALL_SECONDS = 120.0


def transfer_budget_seconds(payload_bytes: int, floor_seconds: float) -> float:
    """Seconds of patience for moving ``payload_bytes``: the payload at
    ``TRANSFER_FLOOR_BYTES_PER_SECOND``, never less than ``floor_seconds``."""
    return max(float(floor_seconds), payload_bytes / TRANSFER_FLOOR_BYTES_PER_SECOND)


__all__ = [
    "SNAPSHOT_DOWNLOAD_STALL_SECONDS",
    "TRANSFER_FLOOR_BYTES_PER_SECOND",
    "transfer_budget_seconds",
]
