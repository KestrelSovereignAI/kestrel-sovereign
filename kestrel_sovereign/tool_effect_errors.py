"""Canonical tool-effect error identities without durable-store imports."""

from dataclasses import dataclass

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


# Where in the journal a turn recorded an uncertain effect (#4712). Each is a
# fixed reason code, never derived from the error it describes.
UNCERTAINTY_PHASES = frozenset({
    # The journal could not tell whether it admitted a claim.
    'claim_admission',
    # The journal could not settle a claim: its row keeps STARTED.
    'claim_settlement',
    # A claimed tool body raised after it started: its claim settles UNCONFIRMED.
    'claimed_effect',
    # Delivery of a started or returned tool's outcome failed afterwards.
    'completion_failure',
    # A native task the turn admitted settled with reconciliation evidence.
    'native_scope',
    # The turn's own terminal error carried reconciliation evidence.
    'turn_terminal',
})


@dataclass(frozen=True)
class ToolEffectUncertaintySite:
    """Where a turn recorded an uncertain effect, in content-free terms (#4712).

    Every field is a Core-made identifier or a fixed code: ``phase`` is one of
    ``UNCERTAINTY_PHASES``; ``attempt_id`` and ``claim_id`` are the journal's
    server-generated UUIDs; ``claim_state`` is the state the journal settles
    the claim with (a settlement that fails adds a separate
    ``claim_settlement`` site whose state is ``STARTED``); ``tool`` is the
    claim's registration name (``tool_registration_name``). It carries no
    arguments, results, messages or caller-supplied identifiers, so a
    transport may log it.

    The journal records one site whenever it records a new uncertainty,
    whether or not it wraps the error, and one for every claimed effect that
    settles uncertain, and keeps them beside the turn's fence.
    """

    phase: str
    attempt_id: str
    claim_id: str | None = None
    claim_state: str | None = None
    tool: str | None = None


class ToolEffectOutcomeUnconfirmed(ResourceOutcomeUnknown):
    """A turn observed an uncertain effect and must not narrate success.

    The journal sets ``sites`` on the instances it creates itself: the
    wrapper it records for an ordinary failure carries that failure's site,
    and the instance it raises to end the turn (``require_confirmed`` or the
    close of a turn without an original terminal) carries every site
    recorded for the turn's input so far, nested turns included. Other
    instances are left empty, and an original error the journal keeps
    unwrapped is never decorated with one: a turn that ends on such an error
    is named at the invoke endpoint by its classes and raise sites only.
    Nothing stops other code from setting ``sites``, so every reader
    re-validates the sites it finds.
    """

    sites: tuple[ToolEffectUncertaintySite, ...] = ()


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
