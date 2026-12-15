"""Canonical tool-effect error identities without durable-store imports."""

from kestrel_sdk.resources import ResourceConflict, ResourceError, ResourceOutcomeUnknown

from kestrel_sovereign.native_store_errors import NativeStoreConflict


class ToolEffectOperationConflict(NativeStoreConflict):
    """An operation key was reused with different input."""


class ToolEffectAttemptSuperseded(NativeStoreConflict):
    """This execution attempt no longer owns admission."""


class ToolEffectAttemptClosed(NativeStoreConflict):
    """The original attempt still exists but no longer admits this work."""


class ToolEffectReconciliationRequired(NativeStoreConflict):
    """An existing operation cannot authorize another execution of its input."""

    def __init__(self, counts: dict[str, int]):
        super().__init__("tool effect operation requires reconciliation")
        self.counts = counts


class ToolEffectJournalUnavailable(ResourceError):
    """A governed effect requires the original initialized durable journal."""


class ToolEffectPrivacyRefused(ResourceError):
    """The current privacy policy cannot retain the evidence needed for effects."""


class ToolEffectOutcomeUnconfirmed(ResourceOutcomeUnknown):
    """A turn observed an uncertain effect and must not narrate success."""


class ToolEffectInputRequired(ResourceConflict):
    """A confirmed checkpoint fences further effects in its originating turn."""


class ToolInputSuspended(ToolEffectInputRequired):
    """An original executor stopped at a confirmed human checkpoint.

    This is host control, not a provider answer or loss of execution authority.
    Inline callbacks remain attached to their original live turn until the
    provider's owned work settles. Batch callers already own their receipts.
    """

    def __init__(self, turn, completed, scope):
        super().__init__('tool_input_required')
        self.turn = turn
        self.completed = completed
        self.scope = scope

    def require_current(self, owner):
        from kestrel_sovereign.execution_custody import require_execution_work
        from kestrel_sovereign.tools.effect_journal import current_tool_effect_turn

        # Provider source tasks, like reader tasks, can predate the turn's
        # ContextVars. Re-present the original revocable scope; never create
        # a replacement turn or treat its description as authorization.
        with self.scope.bind():
            if self.turn is None or current_tool_effect_turn(owner) is not self.turn or not self.turn.operator_input_refs:
                raise ToolEffectJournalUnavailable('Original input suspension turn is unavailable')
            self.turn.require_live(owner)
            self.turn.require_confirmed()
            require_execution_work(owner)
