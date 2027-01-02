"""Weak-referenceable sparse delivery fixture for native receipt-owner tests."""
from types import SimpleNamespace


class ReceiptDelivery(SimpleNamespace):
    """Native DurableDelivery snapshots support the same weak ownership seam."""

    def __init__(self, **fields):
        # Terminal error projection reads the source from the stored event.
        fields.setdefault("event", SimpleNamespace(source="channel.message"))
        super().__init__(**fields)
