"""One content-free failure classification for every tool-effect transport."""

import re
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from kestrel_sdk.resources import observed_outcome_unknown
from kestrel_sovereign.execution_custody import (
    _explicit_control_chain, execution_cleanup_debts, execution_commit_outcome,
    execution_evidence_carriers, is_execution_control_error,
)
from kestrel_sovereign.tool_effect_errors import (
    UNCERTAINTY_PHASES, ToolEffectAttemptClosed, ToolEffectAttemptSuperseded,
    ToolEffectJournalUnavailable, ToolEffectOperationConflict, ToolEffectOutcomeUnconfirmed,
    ToolEffectPrivacyRefused, ToolEffectReconciliationRequired, ToolEffectUncertaintySite,
)


@dataclass(frozen=True)
class ToolEffectFailure:
    status_code: int
    code: str
    message: str
    reconciliation_required: bool = False
    details: list[dict[str, Any]] | None = None


def tool_effect_failure(error: BaseException) -> ToolEffectFailure | None:
    """Never turn execution-control evidence into an ordinary API failure."""
    if is_execution_control_error(error):
        return None
    if observed_outcome_unknown(error):
        return ToolEffectFailure(502, 'tool_effect_outcome_unconfirmed',
            'The tool outcome is uncertain. Reconcile before sending another operation.', True)
    originals = tuple(_explicit_control_chain(error))
    for original in originals:
        if issubclass(type(original), ToolEffectReconciliationRequired):
            return ToolEffectFailure(409, 'tool_effect_reconciliation_required',
                'Reconcile the previous tool effects before starting another operation.', True,
                details=[{'counts': dict(original.counts)}])
        if issubclass(type(original), ToolEffectOperationConflict):
            return ToolEffectFailure(409, 'tool_effect_operation_conflict',
                'The operation identity was reused with different input.', True)
        if issubclass(type(original), ToolEffectAttemptSuperseded):
            return ToolEffectFailure(409, 'tool_effect_attempt_superseded',
                'A newer attempt owns this operation.', True)
        if issubclass(type(original), ToolEffectAttemptClosed):
            return ToolEffectFailure(409, 'tool_effect_attempt_closed',
                'This operation no longer admits tool effects.', True)
    for original in originals:
        if issubclass(type(original), ToolEffectPrivacyRefused):
            return ToolEffectFailure(403, 'tool_effect_privacy_mode_refused',
                'The current privacy policy does not allow durable tool effects.')
        if issubclass(type(original), ToolEffectJournalUnavailable):
            return ToolEffectFailure(503, 'tool_effect_journal_unavailable',
                'The durable tool-effect journal is unavailable.')
    return None


# A described cause graph names at most this many carriers...
MAX_DESCRIBED_CAUSES = 16
# ...and at most this many uncertainty sites.
MAX_DESCRIBED_SITES = 16
# A registration name has at most this many parts.
MAX_REGISTRATION_PARTS = 4
_CODE_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_.<>]{0,199}')
_REGISTRATION_PART = re.compile(r'[A-Za-z_][A-Za-z0-9_.-]{0,99}')
_CLAIM_STATES = frozenset({'STARTED', 'RETURNED_OK', 'RETURNED_ERROR', 'UNCONFIRMED', 'NOT_EXECUTED'})
_COMMIT_OUTCOMES = frozenset({'committed', 'unknown'})

# Native descriptors: reading through them runs no application attribute hook,
# as the classifiers above read ``__cause__`` and ``exceptions`` (#4712).
_TYPE_MODULE = type.__dict__['__module__']
_TYPE_QUALNAME = type.__dict__['__qualname__']
_TRACEBACK = BaseException.__traceback__


def _code_name(value: object) -> str:
    return value if type(value) is str and _CODE_NAME.fullmatch(value) else '?'


def _vetted(value: object, allowed: frozenset[str]) -> str:
    return value if type(value) is str and value in allowed else '?'


def _journal_id(value: object) -> str | None:
    """A journal-made UUID, exactly as the journal writes it, else None."""
    if type(value) is not str:
        return None
    try:
        return value if str(UUID(value)) == value else None
    except ValueError:
        return None


def tool_registration_name(registration: object) -> str | None:
    """The name of a journal claim's registration, as its door built it (#4712).

    A registration is the list each door passes to ``execute_tool_effect``:
    its kind, owner and tool names (``['feature_subagent', 'github',
    'github']``, ``['GitHubFeature', 'add_github_issue_comment']``),
    sometimes followed by native evidence. Only its leading strings are
    named, at most ``MAX_REGISTRATION_PARTS``, each printed as ``?`` unless
    it reads as a name (letters, digits, ``_``, ``.`` and ``-``), so an
    owner named by a DID or a remote MCP connection prints as ``?``;
    anything after the first non-string, such as a native action's context,
    is never read.
    """
    if type(registration) is not list and type(registration) is not tuple:
        return None
    parts = []
    for part in registration[:MAX_REGISTRATION_PARTS]:
        if type(part) is not str:
            break
        parts.append(part if _REGISTRATION_PART.fullmatch(part) else '?')
    return '/'.join(parts) or None


def _vetted_tool(value: object) -> str:
    if type(value) is not str:
        return '?'
    parts = value.split('/')
    if len(parts) > MAX_REGISTRATION_PARTS:
        return '?'
    return '/'.join(part if part == '?' or _REGISTRATION_PART.fullmatch(part) else '?'
                    for part in parts)


def _type_attribute(descriptor, kind: type) -> object:
    """A type's own name attribute through its native getter, else None.

    A heap class with no ``__module__`` in its namespace (one made by
    ``type()`` under globals without ``__name__``) has none, and the getter
    raises ``AttributeError``; classification never reads it, so the
    description must not depend on it either (#4712).
    """
    try:
        return descriptor.__get__(kind)
    except AttributeError:
        return None


def _class_name(kind: type) -> str:
    """``module.qualname`` of a class, each part ``?`` unless it reads as code."""
    return (f"{_code_name(_type_attribute(_TYPE_MODULE, kind))}."
            f"{_code_name(_type_attribute(_TYPE_QUALNAME, kind))}")


def _raise_site(error: BaseException) -> str:
    """The code location that raised ``error``: module, function and line only.

    Each part that is missing or not a code name prints as ``?``. Only
    native frame, code and traceback attributes are read, never a local.
    """
    traceback = _TRACEBACK.__get__(error, type(error))
    if traceback is None:
        return '?'
    while traceback.tb_next is not None:
        traceback = traceback.tb_next
    frame = traceback.tb_frame
    module = dict.get(frame.f_globals, '__name__')
    function = getattr(frame.f_code, 'co_qualname', None)
    line = traceback.tb_lineno
    return (f"{_code_name(module)}.{_code_name(function)}:"
            f"{line if type(line) is int else '?'}")


def describe_uncertainty_site(site: object) -> str | None:
    """Re-validate a journal site before any of it crosses into a log."""
    if type(site) is not ToolEffectUncertaintySite:
        return None
    fields = [f"phase={_vetted(site.phase, UNCERTAINTY_PHASES)}",
              f"attempt={_journal_id(site.attempt_id) or '?'}"]
    if site.claim_id is not None or site.claim_state is not None:
        fields.append(f"claim={_journal_id(site.claim_id) or '?'} "
                      f"claim_state={_vetted(site.claim_state, _CLAIM_STATES)}")
    if site.tool is not None:
        fields.append(f"tool={_vetted_tool(site.tool)}")
    return ' '.join(fields)


def carried_uncertainty_sites(carrier: BaseException) -> tuple[ToolEffectUncertaintySite, ...]:
    """The sites a journal-made ``ToolEffectOutcomeUnconfirmed`` carries.

    Only an instance of exactly that class is read, so no subclass hook runs,
    and its instance dictionary is read through ``dict.get``; anything else
    carries none.
    """
    if type(carrier) is not ToolEffectOutcomeUnconfirmed:
        return ()
    sites = dict.get(vars(carrier), 'sites', ())
    if type(sites) is not tuple:
        return ()
    return tuple(site for site in sites if type(site) is ToolEffectUncertaintySite)


def describe_tool_effect_causes(error: BaseException) -> str:
    """Describe a tool-effect failure's explicit cause graph without its content (#4712).

    Each carrier ``execution_evidence_carriers`` yields is named by its class
    and the module, function and line that raised it. The uncertainty sites
    the journal recorded are named, each once, on the first carrier that
    carries it. Messages, arguments, results, frame locals and file paths are
    never read, so a transport may log the description beside a content-free
    client response.

    It should not fail where classification succeeded: the invoke endpoint
    logs it between classifying a failure and raising the response, and
    logs a fixed line in its place if it does. Class and traceback fields
    are read through native descriptors, sites through ``dict.get`` on the
    carrier's instance dictionary, and a missing class or frame name prints
    as ``?``. The commit outcome and cleanup-debt count, the
    native evidence the journal fences on, are read from each carrier's
    ``__dict__``, as classification's execution-control check already did; a
    transport describes only errors that check found free of control. At
    most ``MAX_DESCRIBED_CAUSES`` carriers and ``MAX_DESCRIBED_SITES`` sites
    are named; the rest are counted.
    """
    carriers = execution_evidence_carriers(error)
    described = []
    # By identity: a forged site's fields could hook equality or hashing.
    seen: set[int] = set()
    named = 0
    for carrier in carriers[:MAX_DESCRIBED_CAUSES]:
        entry = f"{_class_name(type(carrier))}@{_raise_site(carrier)}"
        sites = []
        for site in carried_uncertainty_sites(carrier):
            if id(site) not in seen:
                seen.add(id(site))
                sites.append(site)
        shown = sites[:max(MAX_DESCRIBED_SITES - named, 0)]
        named += len(shown)
        texts = [describe_uncertainty_site(site) for site in shown]
        if len(sites) > len(shown):
            texts.append(f"+{len(sites) - len(shown)} more sites")
        if texts:
            entry += f"[{'; '.join(texts)}]"
        described.append(entry)
    omitted = len(carriers) - len(described)
    if omitted:
        described.append(f"+{omitted} more")
    outcome = execution_commit_outcome(error)
    return (f"commit_outcome={_vetted(outcome, _COMMIT_OUTCOMES) if outcome is not None else 'none'} "
            f"cleanup_debts={len(execution_cleanup_debts(error))} "
            f"causes={' <- '.join(described)}")
