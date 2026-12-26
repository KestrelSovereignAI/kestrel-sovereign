"""What the remote-inference visual fixture checks, kept apart to run offline.

The live fixture is ``tests/integration/test_visual_computer_remote_inference.py``;
``tests/unit/test_visual_remote_checks.py`` drives these checks with recorded
``llm.usage`` lines. Each check raises :class:`AssertionError` itself rather
than through ``assert``, so it still holds under ``python -O``.
"""
import json
import logging

#: Remote routes this fixture can configure, by the adapter that serves them.
REMOTE_ROUTE_ADAPTERS = {"openai:plan": "CodexAdapter"}

#: The logger whose ``llm.usage`` lines name the provider and model of each
#: inference call (``LLMService._log_llm_call``).
USAGE_LOGGER = "kestrel_sovereign.llm.service"
USAGE_FORMAT = "llm.usage: %s"

#: The fields of each call kept in the custody record.
CALL_FIELDS = ("provider", "model", "success", "duration_ms")

#: What the plan endpoint answers when visual inference fails: the planner
#: maps every provider failure to ``ResourceUnsupported`` without its cause.
LOCAL_ONLY_REFUSAL = (422, {"error": {"code": "visual_unsupported"}})

#: What the fixture must have recorded once the run returns: each is written
#: by one of its callbacks, so a run that skipped one cannot pass.
RECORDED_BY_CALLBACKS = ("privacy_permits_cloud", "local_only_refusal", "inference_calls")


def remote_llm_config(route: str, model: str) -> dict:
    """The host's whole ``[llm]`` section: one cloud route, nothing to fall back to."""
    if route not in REMOTE_ROUTE_ADAPTERS:
        raise ValueError(f"unsupported remote route {route!r}; supported: {sorted(REMOTE_ROUTE_ADAPTERS)}")
    if not isinstance(model, str) or not model.strip() or model != model.strip():
        raise ValueError(f"the remote model must be named exactly, got {model!r}")
    vendor, route_name = route.split(":", 1)
    return {"route_priority": [route], "vendors": {vendor: {"is_cloud": True,
            "routes": {route_name: {"adapter": REMOTE_ROUTE_ADAPTERS[route], "model": model}}}}}


class UsageRecords(logging.Handler):
    """Collect the ``llm.usage`` records the inference router emits."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.records = []

    def emit(self, record):
        if record.msg == USAGE_FORMAT and record.args:
            self.records.append(json.loads(record.args[0]))


def require_observable(logger: logging.Logger) -> None:
    """Fail unless ``llm.usage`` lines would reach a handler on ``logger``.

    Without them the refusal check would pass on no evidence at all.
    """
    # ``isEnabledFor`` is also False for a logger that logging config disabled.
    if not logger.isEnabledFor(logging.INFO):
        raise AssertionError(f"{logger.name} does not emit INFO records; inference calls cannot be observed")


def summarize(calls: list) -> list:
    return [{field: call.get(field) for field in CALL_FIELDS} for call in calls]


def check_cloud_permitted(mode: str, processing: str) -> None:
    """The agent itself must permit cloud inference; the fixture never grants it."""
    if processing != "cloud":
        raise AssertionError(f"the agent's privacy mode {mode!r} keeps processing {processing!r}; "
                             "remote inference must be permitted by the agent, not by the fixture")


def check_local_only_refusal(status: int, body, calls: list) -> None:
    """Planning while local-only must be refused, with no inference call at all.

    The host has no local route, so any call in the refusal window reached a
    provider it must not have. A call cancelled mid-flight writes no usage
    line; the refusal's own answer is checked as well for that reason.
    """
    if (status, body) != LOCAL_ONLY_REFUSAL:
        raise AssertionError(f"planning while local-only answered {status} {body!r}, "
                             f"not the refusal {LOCAL_ONLY_REFUSAL}")
    if calls:
        raise AssertionError(f"local-only planning made inference calls: {summarize(calls)}")


def check_callbacks_recorded(custody: dict) -> None:
    """Every check ran: the shared run called each of the fixture's callbacks."""
    missing = [key for key in RECORDED_BY_CALLBACKS if key not in custody]
    if missing:
        raise AssertionError(f"the run returned without the fixture's checks recording {missing}")


def check_served_by(calls: list, route: str, model: str) -> None:
    """Every planning call named the route and model, and one succeeded.

    For ``openai:plan`` the logged model is the one Codex reports having run
    (``LLMService._response_model_id``), not only the one requested.
    """
    if not calls:
        raise AssertionError("no inference call was recorded for the plan")
    elsewhere = [call for call in calls if call.get("provider") != route or call.get("model") != model]
    if elsewhere:
        raise AssertionError(f"planning reached something other than {route}/{model}: {summarize(elsewhere)}")
    if not any(call.get("success") is True for call in calls):
        raise AssertionError(f"no planning call to {route}/{model} succeeded: {summarize(calls)}")
