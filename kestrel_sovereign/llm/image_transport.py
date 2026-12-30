"""How a strict visual observation reached a model, read from what was sent.

#3712 (rulings rv-3712-2 and rv-3712-3 on that issue) asks every attempt that
received a visual observation to report the image format actually attached,
not the one a route declared. The attaching code is each adapter's own
``create_messages``, and ``attach_images_to_last_user_message`` returns the
list unchanged when that builds no user message, so a declaration or a passed
gate is not evidence that an image went out. This module classifies the
outgoing payload itself. Every value is from a closed set: no provider text,
no content.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from kestrel_sdk.llm import VisionInputMode

OPENAI_IMAGE_URL = VisionInputMode.OPENAI_IMAGE_URL.value
ANTHROPIC_CONTENT_BLOCK = VisionInputMode.ANTHROPIC_CONTENT_BLOCK.value
GEMINI_INLINE_DATA = VisionInputMode.GEMINI_INLINE_DATA.value
OLLAMA_IMAGES = VisionInputMode.OLLAMA_IMAGES.value
# The Codex app-server's own input items, after the adapter has rewritten the
# OpenAI-shaped parts it was given.
CODEX_LOCAL_IMAGE = "codex_local_image"
CODEX_IMAGE_URL = "codex_image_url"
# What "sent" means differs by who owns the write (#4724, rv-4724-1). A row
# records the format the image left in, never that a model received it.
# - Codex: the adapter owns the pipe, so a Codex transport is recorded as the
#   ``turn/start`` frame carrying the image is written to the app-server's
#   stdin. A failure before that write leaves the row ``not_sent``; anything
#   after it, including a timeout or the process exiting, keeps the transport.
# - Every other route the strict gate admits: the client library owns the
#   write, so "sent" means the request carrying the image was handed to the
#   route's adapter (``LLMService._admit_sent_images``, just before the adapter
#   call). A failure inside the adapter or its library before the HTTP write
#   still reads as sent: the row over-claims, the safe direction. The managed
#   remote lease route is held to the same check once its lease's statement
#   admits the image (#4698).
NOT_SENT = "not_sent"
UNKNOWN = "unknown"

# What a caller is told when a route cannot take a visual observation. The
# reason travels separately, as an enumerated check.
VISION_REFUSAL_TEXT = "selected route cannot transport this visual observation"

# Why a visual plan is refused before it observes, when the model-call row
# that would record which provider saw the screen cannot be written (#4699,
# rv-4699-1): no store is attached, or the last write failed and none has
# landed since.
ATTRIBUTION_STORE_UNAVAILABLE = "visual_attribution_store_unavailable"
ATTRIBUTION_STORE_FAILING = "visual_attribution_store_failing"

# What a visual plan's ``attribution_state`` says about its model-call rows
# (#4699): every row written with its identifiers as sent; a row failed to
# write (rv-4699-1); a row written without them, as the store's privacy mode
# requires (rv-4699-2). A repeated step reports ``not_retained`` instead,
# because step records do not keep the attribution.
ATTRIBUTION_FIRST_CALL = "first_call"
ATTRIBUTION_NOT_RECORDED = "not_recorded"
ATTRIBUTION_METADATA_WITHHELD = "metadata_withheld"
ATTRIBUTION_NOT_RETAINED = "not_retained"

# Whether a visual plan's screenshot reached any provider, from its attempt
# rows (#4709, rv-4709-1): ``none`` only when every attempt row says
# ``not_sent``; ``unknown`` once any row failed to write, which never reads as
# ``none``; ``some`` otherwise.
IMAGE_SENT_NONE = "none"
IMAGE_SENT_SOME = "some"
IMAGE_SENT_UNKNOWN = "unknown"
IMAGE_SENT_STATES = (IMAGE_SENT_NONE, IMAGE_SENT_SOME, IMAGE_SENT_UNKNOWN)

# The formats an adapter's ``attach_images_to_last_user_message`` builds.
ATTACHABLE_FORMATS = frozenset({
    OPENAI_IMAGE_URL, ANTHROPIC_CONTENT_BLOCK, GEMINI_INLINE_DATA, OLLAMA_IMAGES,
})

IMAGE_TRANSPORTS = frozenset({
    OPENAI_IMAGE_URL, ANTHROPIC_CONTENT_BLOCK, GEMINI_INLINE_DATA, OLLAMA_IMAGES,
    CODEX_LOCAL_IMAGE, CODEX_IMAGE_URL, NOT_SENT, UNKNOWN,
})


# The strict visual gate's checks, in the order they run (rv-3712-2 condition
# 1, rv-3712-3a Q1 condition 1). An attempt reports the checks that passed and,
# when refused, the first that failed.
ROUTE_DECLARED = "route_declared"  # the route says it takes images (only when it says anything)
TRANSPORT_FORMAT = "transport_format"  # the image format is one an adapter here builds
ADAPTER_ATTACH = "adapter_attach"  # the adapter can fold images into its request
MODEL_DISCOVERED = "model_discovered"  # discovery says the concrete model sees images
LEASE_MODEL_EVIDENCE = "lease_model_evidence"  # a managed lease whose provider stated nothing about the served model
LEASE_MODEL_STATEMENT = "lease_model_statement"  # the lease provider's statement says the served model takes images (#4698)
CODEX_CATALOG = "codex_catalog"  # the Codex catalog entry of the model the turn selected
PAYLOAD_CARRIES_IMAGE = "payload_carries_image"  # the outgoing request holds the image

VISION_CHECKS = frozenset({
    ROUTE_DECLARED, TRANSPORT_FORMAT, ADAPTER_ATTACH, MODEL_DISCOVERED, LEASE_MODEL_EVIDENCE,
    LEASE_MODEL_STATEMENT, CODEX_CATALOG, PAYLOAD_CARRIES_IMAGE,
})


# The row keys :meth:`VisionAdmission.record` writes. The service owns them:
# caller metadata never supplies one, since health reads ``refused_check``.
IMAGE_RECORD_KEYS = ("image_transport", "vision_admission", "refused_check")


@dataclass
class VisionAdmission:
    """What one attempt's strict image admission found, filled as it runs.

    The service records its own checks before dispatch. A Codex attempt,
    which selects its model and attaches the image itself, records its
    checks and transport inside the attempt, once per turn it runs. One
    attempt can run a second turn (the idle retry), so the record keeps the
    last turn that sent the image: a later turn that fails or is refused
    before sending cannot report the attempt as ``not_sent``, nor mark it
    refused. ``record`` is the row metadata, enumerated values only.
    """

    checks: list[str] = field(default_factory=list)
    attempt_checks: list[str] = field(default_factory=list)
    transport: Optional[str] = None
    refused_check: Optional[str] = None
    # The checks and format of the last turn of this attempt that sent the
    # image. Kept across turns and gate re-runs: what was sent stays sent.
    delivered: Optional[tuple[tuple[str, ...], str]] = None

    def start(self) -> None:
        """Begin a fresh evaluation: a gate that runs again forgets the last."""
        self.checks = []
        self.attempt_checks = []
        self.transport = None
        self.refused_check = None

    def passed(self, check: str) -> None:
        if check not in VISION_CHECKS:
            raise ValueError(f"unknown vision check {check!r}")
        self.checks.append(check)

    def begin_attempt(self) -> None:
        """An adapter's attempt starts and has sent nothing yet.

        Also forgets a previous turn's findings when the adapter retries.
        Until an adapter calls this, an attempt that never classified its
        payload reports ``unknown``, not ``not_sent``.
        """
        self.attempt_checks = []
        self.transport = NOT_SENT
        self.refused_check = None

    def attempt_passed(self, check: str) -> None:
        if check not in VISION_CHECKS:
            raise ValueError(f"unknown vision check {check!r}")
        self.attempt_checks.append(check)

    def sent(self, transport: str) -> None:
        if transport not in IMAGE_TRANSPORTS:
            raise ValueError(f"unknown image transport {transport!r}")
        self.transport = transport
        if transport != NOT_SENT:
            self.delivered = (tuple(self.attempt_checks), transport)

    def refused(self, check: str) -> None:
        if check not in VISION_CHECKS:
            raise ValueError(f"unknown vision check {check!r}")
        self.refused_check = check
        self.transport = NOT_SENT

    def record(self) -> dict[str, Any]:
        if self.delivered is not None:
            attempt_checks, transport = self.delivered
            return {"image_transport": transport, "vision_admission": [*self.checks, *attempt_checks]}
        record: dict[str, Any] = {
            "image_transport": self.transport if self.transport is not None else UNKNOWN,
            "vision_admission": [*self.checks, *self.attempt_checks],
        }
        if self.refused_check is not None:
            record["refused_check"] = self.refused_check
        return record


def _settle(found: set[str]) -> str:
    if not found:
        return NOT_SENT
    if len(found) == 1:
        return next(iter(found))
    return UNKNOWN


def _part_transport(part: dict[str, Any]) -> str | None:
    kind = part.get("type")
    if kind == "image_url":
        return OPENAI_IMAGE_URL
    if kind == "image":
        source = part.get("source")
        if isinstance(source, dict) and source.get("type") == "base64":
            return ANTHROPIC_CONTENT_BLOCK
        return UNKNOWN
    if "inline_data" in part:
        return GEMINI_INLINE_DATA
    if isinstance(kind, str) and "image" in kind:
        # An image part in a shape no adapter here builds.
        return UNKNOWN
    return None


def classify_image_transport(messages: Iterable[Any]) -> str:
    """The image format carried by an outgoing chat payload.

    Returns one value of :data:`IMAGE_TRANSPORTS` other than the Codex ones:
    the single format every image part uses, ``not_sent`` when no message
    carries an image, and ``unknown`` for a shape no adapter here builds or
    for more than one format in one payload.
    """
    found: set[str] = set()
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("images"):
            found.add(OLLAMA_IMAGES)
        for key in ("content", "parts"):
            parts = message.get(key)
            if not isinstance(parts, list):
                continue
            for part in parts:
                if isinstance(part, dict):
                    transport = _part_transport(part)
                    if transport is not None:
                        found.add(transport)
    return _settle(found)


def classify_codex_turn_input(items: Iterable[Any]) -> str:
    """The image format carried by a Codex app-server ``turn/start`` input."""
    found: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "localImage":
            found.add(CODEX_LOCAL_IMAGE)
        elif kind == "image":
            found.add(CODEX_IMAGE_URL)
        elif isinstance(kind, str) and "image" in kind.lower():
            found.add(UNKNOWN)
    return _settle(found)
