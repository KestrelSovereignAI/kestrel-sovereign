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

#: The largest snapshot a restore downloads (#4368): about three times the
#: largest measured, 2.42 GB on 2026-12-03. A restore holds the whole
#: download in memory, so it stops reading, and fails, past this many bytes.
#: When nothing names the size of a download (no manifest, no upload record,
#: no ``Content-Length``), the download is held to the budget this size buys
#: at ``TRANSFER_FLOOR_BYTES_PER_SECOND``, the slowest rate a transfer is
#: allowed: about 4.5 hours, so a gateway trickling bytes too slowly for the
#: stall interval to fire still ends.
MAX_SNAPSHOT_BYTES = 8 * 1024**3


def transfer_budget_seconds(payload_bytes: int, floor_seconds: float) -> float:
    """Seconds of patience for moving ``payload_bytes``: the payload at
    ``TRANSFER_FLOOR_BYTES_PER_SECOND``, never less than ``floor_seconds``."""
    return max(float(floor_seconds), payload_bytes / TRANSFER_FLOOR_BYTES_PER_SECOND)


__all__ = [
    "MAX_SNAPSHOT_BYTES",
    "SNAPSHOT_DOWNLOAD_STALL_SECONDS",
    "TRANSFER_FLOOR_BYTES_PER_SECOND",
    "transfer_budget_seconds",
]
