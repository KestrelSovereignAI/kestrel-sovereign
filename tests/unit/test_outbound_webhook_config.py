import json

import pytest

from kestrel_sovereign.features.webhooks.outbound import (
    OutboundWebhookConfigurationError,
    load_outbound_webhooks,
)


def test_destination_configuration_is_scoped_and_secrets_are_not_repr():
    environment = {
        "KESTREL_OUTBOUND_WEBHOOKS": json.dumps(
            {
                "did:test:first": {"alerts": {"url_env": "FIRST_URL", "bearer_token_env": "FIRST_TOKEN"}},
                "did:test:second": {"alerts": {"url_env": "SECOND_URL"}},
            }
        ),
        "FIRST_URL": "https://example.com/?sig=private-signature",
        "FIRST_TOKEN": "private-bearer",
    }

    assert load_outbound_webhooks(environment, "did:test:other") == {}
    destinations = load_outbound_webhooks(environment, "did:test:first")
    assert list(destinations) == ["alerts"]
    assert destinations["alerts"].url.get_secret_value() == environment["FIRST_URL"]
    assert destinations["alerts"].bearer_token.get_secret_value() == environment["FIRST_TOKEN"]
    assert "private-" not in repr(destinations)
    with pytest.raises(ValueError, match="Missing environment secret.*alerts"):
        load_outbound_webhooks(environment, "did:test:second")


@pytest.mark.parametrize(
    "invalid",
    [
        '{"did:test:first":{"alerts":{"url":"private-signed-url"}}}',
        '{"did:test:first":{"Acme Alerts":{"url_env":"TEAMS_URL"}}}',
        '{"did:test:first":{"alerts":{"url_env":"private-signed-url"}}}',
    ],
)
def test_invalid_config_refuses_inline_secrets_and_unsafe_names(invalid):
    assert load_outbound_webhooks({"KESTREL_OUTBOUND_WEBHOOKS": invalid}, "did:test:other") == {}
    with pytest.raises(ValueError, match="Invalid KESTREL_OUTBOUND_WEBHOOKS") as failed:
        load_outbound_webhooks({"KESTREL_OUTBOUND_WEBHOOKS": invalid}, "did:test:first")
    assert "private-signed-url" not in str(failed.value)
    assert failed.value.__context__ is None


def test_configured_destination_requires_the_paired_sdk(monkeypatch):
    env = {
        "KESTREL_OUTBOUND_WEBHOOKS": '{"did:test:first":{"alerts":{"url_env":"ALERTS_URL"}}}',
        "ALERTS_URL": "https://example.com/?sig=private-signature",
    }
    monkeypatch.setattr("kestrel_sovereign.features.webhooks.outbound.find_spec", lambda _: None)
    assert load_outbound_webhooks(env, "did:test:other") == {}
    with pytest.raises(OutboundWebhookConfigurationError, match="SDK build containing kestrel_sdk.webhooks"):
        load_outbound_webhooks(env, "did:test:first")
