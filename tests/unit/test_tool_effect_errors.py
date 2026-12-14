"""Lightweight classification keeps original store and journal error identities."""

import asyncio

from kestrel_sovereign import tool_effect_errors, tool_effect_store
from kestrel_sovereign.a2a.stores.unified import base
from kestrel_sovereign.execution_custody import (
    is_host_control_error,
    is_tool_execution_terminal_error,
)
from kestrel_sovereign.native_store_errors import NativeStoreConflict
from kestrel_sovereign.tools import effect_journal
from kestrel_sovereign.tools.effect_failures import tool_effect_failure


def test_existing_store_and_journal_exports_preserve_exact_error_types():
    assert base.NativeStoreConflict is NativeStoreConflict is tool_effect_store.NativeStoreConflict
    for module, names in (
        (tool_effect_store, (
            "ToolEffectOperationConflict", "ToolEffectAttemptSuperseded",
            "ToolEffectAttemptClosed", "ToolEffectReconciliationRequired",
        )),
        (effect_journal, (
            "ToolEffectJournalUnavailable", "ToolEffectPrivacyRefused",
            "ToolEffectOutcomeUnconfirmed", "ToolEffectInputRequired", "ToolInputSuspended",
        )),
    ):
        for name in names:
            assert getattr(module, name) is getattr(tool_effect_errors, name)


def test_original_terminal_and_suspension_evidence_are_not_flattened_to_cancellation():
    suspended = effect_journal.ToolInputSuspended(None, (), None)
    original = tool_effect_store.ToolEffectReconciliationRequired({"STARTED": 1})
    carrier = RuntimeError("delivery wrapper")
    carrier.__cause__ = original
    group = BaseExceptionGroup("concurrent failures", [asyncio.CancelledError(), carrier])
    assert is_host_control_error(suspended)
    assert not is_host_control_error(original)
    assert is_tool_execution_terminal_error(group)
    failure = tool_effect_failure(group)
    assert failure is not None and failure.reconciliation_required
    assert failure.details == [{"counts": {"STARTED": 1}}]
    assert is_tool_execution_terminal_error(effect_journal.ToolEffectOutcomeUnconfirmed())
    assert not is_tool_execution_terminal_error(effect_journal.ToolEffectPrivacyRefused())
    assert not is_tool_execution_terminal_error(asyncio.CancelledError())
