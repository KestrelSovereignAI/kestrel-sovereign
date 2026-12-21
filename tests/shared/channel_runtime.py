"""The installed Telegram channel runtime, as the host knows it (#4586).

A test that stands in for a bridged channel proxy without its constructor
(``object.__new__(ProxyFeature)``) must still carry the installed runtime the
constructor would set: the host keys which sender-proof scheme it accepts on
that runtime's distribution, never on the channel type the child reports.
"""

from kestrel_sovereign.feature_registry import InstalledFeatureRuntime


def telegram_channel_runtime() -> InstalledFeatureRuntime:
    return InstalledFeatureRuntime(
        class_name="TelegramFeature",
        entry_point="tg.feature:TelegramFeature",
        distribution="kestrel-channel-telegram",
        runtime="isolated-venv",
        service="tg-service",
    )
