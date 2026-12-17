"""Operator-owned configuration for named outbound webhooks."""

from collections.abc import Mapping
from importlib.util import find_spec
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    SecretStr,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)

_CONFIG_ENV = "KESTREL_OUTBOUND_WEBHOOKS"
_EnvName = Annotated[str, StringConstraints(pattern=r"^[A-Z_][A-Z0-9_]*$")]
_DestinationName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]


class OutboundWebhookConfigurationError(ValueError):
    """This agent cannot expose its outbound webhook configuration."""


class _DestinationReferences(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    url_env: _EnvName
    bearer_token_env: _EnvName | None = None


class OutboundWebhook(BaseModel):
    """Resolved destination bound to one agent at feature initialization."""

    model_config = ConfigDict(frozen=True)

    url: SecretStr
    bearer_token: SecretStr | None


_AgentConfiguration = TypeAdapter(dict[str, object])
_Destinations = TypeAdapter(dict[_DestinationName, _DestinationReferences])


def load_outbound_webhooks(environ: Mapping[str, str], agent_did: str) -> dict[str, OutboundWebhook]:
    """Load only the destinations explicitly assigned to this agent's DID."""
    raw = environ.get(_CONFIG_ENV)
    if raw is None:
        return {}
    try:
        agents = _AgentConfiguration.validate_json(raw, strict=True)
        references = _Destinations.validate_python(agents.get(agent_did, {}), strict=True)
    except ValidationError:
        references = None
    if references is None:
        raise OutboundWebhookConfigurationError(f"Invalid {_CONFIG_ENV} configuration")

    destinations = {}
    for name, reference in references.items():
        url = environ.get(reference.url_env)
        token = environ.get(reference.bearer_token_env) if reference.bearer_token_env else None
        if not url or (reference.bearer_token_env and not token):
            raise OutboundWebhookConfigurationError(
                f"Missing environment secret for webhook destination '{name}'"
            )
        destinations[name] = OutboundWebhook(
            url=SecretStr(url), bearer_token=SecretStr(token) if token else None
        )
    if destinations and find_spec("kestrel_sdk.webhooks") is None:
        raise OutboundWebhookConfigurationError(
            "Outbound webhooks require an SDK build containing kestrel_sdk.webhooks"
        )
    return destinations
