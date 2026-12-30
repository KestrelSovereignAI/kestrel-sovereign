"""Who may change an agent's security policy, and the record of each decision.

Policy is whatever outlasts the call in front of the operator: a tool
permission, a global Auto tier that lasts, an approval scoped to the session
or for good, a remembered auto-approve rule. Only the Sovereign may change it,
from any door: the HTTP routes, a typed chat command, or the model calling a
SecurityFeature tool (rulings rv-security-routes-1 and -2).

Deciding one pending request is not policy, but it is a person's decision:
a console operator may approve once or deny, and the model never decides at
all (rv-security-routes-3).

This module holds what every door shares, so the doors cannot drift: who is
an operator and who holds policy authority, the error codes a client may act
on, how long the Sovereign has to answer a request only the Sovereign may
approve, and the one log line each decision writes.
"""

import logging
from typing import Optional

from kestrel_sovereign.auth import (
    AuthMethod,
    CallerContext,
    CallerRole,
    caller_identity_digest,
)
from kestrel_sovereign.logging_config import get_correlation_id

#: The credentials a console operator presents: the host key itself
#: (``X-API-Key``, the Sovereign's own or a delegated operator key), a browser
#: login, or a token ``/auth/token`` minted for an allowlisted email. Named
#: rather than inferred from the role, because A2A and MCP transport callers
#: are ``CallerRole.AUTHENTICATED`` too, and a security control must not open
#: to a peer agent or an MCP client (rv-security-routes-1).
SECURITY_OPERATOR_AUTH_METHODS: frozenset[AuthMethod] = frozenset(
    {AuthMethod.API_KEY, AuthMethod.OAUTH_SESSION, AuthMethod.JWT}
)

SECURITY_OPERATOR_MESSAGE = "A console operator login or the host key is required."
SOVEREIGN_AUTHORITY_MESSAGE = "Changing security policy requires Sovereign authority."


def is_security_operator(caller: Optional[CallerContext]) -> bool:
    """Whether ``caller`` is a person at the console, or the host key.

    Admits the controls that grant nothing lasting: approving one pending
    call once, denying, cancelling, turning Auto off.
    """
    return (
        caller is not None
        and caller.role is not CallerRole.ANONYMOUS
        and caller.auth_method in SECURITY_OPERATOR_AUTH_METHODS
    )


def is_lasting_decision(approved: bool, scope: str, *, remember: bool = False) -> bool:
    """Whether approving with ``scope`` (and ``remember``) outlasts the call.

    A session or permanent scope writes a permission row, and a remembered
    approval writes an auto-approve rule. A denial writes neither, whatever
    scope it names.
    """
    return approved and (scope != "once" or remember)


def holds_policy_authority(caller: Optional[CallerContext]) -> bool:
    """Whether ``caller`` may change what outlasts the call in front of it.

    The Sovereign's own authority, which a delegated operator key does not
    hold (#4613): a permission granted here applies to every later turn.
    """
    return getattr(caller, "has_host_authority", False) is True

#: The request needs the Sovereign's own key. A client may act on this code:
#: the console asks for the host key on it, and on no other (rv-security-routes-2).
SOVEREIGN_AUTHORITY_REQUIRED = "sovereign_authority_required"

#: The caller is not a console operator at all (a transport, an anonymous
#: request). No credential the console could supply would change that, so the
#: console does not prompt on it.
SECURITY_OPERATOR_REQUIRED = "security_operator_required"

#: The decision has no person behind it: the model calling a tool, a relayed
#: or signal-driven turn, or a private-channel turn's own command.
OWNER_DECISION_REQUIRED_CODE = "owner_decision_required"

#: Every code a decider refusal carries. The approval route answers each with
#: a 403: the request is still pending, and this caller may not decide it.
DECIDER_REFUSAL_CODES = frozenset({
    SOVEREIGN_AUTHORITY_REQUIRED,
    SECURITY_OPERATOR_REQUIRED,
    OWNER_DECISION_REQUIRED_CODE,
})

#: How long the Sovereign has to decide a request only the Sovereign may
#: approve. ``request_approval`` refuses an unbounded window for such requests.
SOVEREIGN_APPROVAL_SECONDS = 300

_decision_log = logging.getLogger(__name__)


def log_policy_decision(
    caller: Optional[CallerContext],
    *,
    gate: str,
    action: str,
    outcome: str,
) -> None:
    """Write the one structured line a security policy decision leaves.

    ``gate`` names the check that decided (``operator``, ``policy`` or
    ``sovereign_approval``), ``action`` what was asked, and ``outcome`` how it
    ended. The caller is recorded by digest and authentication method, never
    by raw identity, with the request's correlation id so the line can be
    joined to the request that made it.

    Until the audit table carries caller columns this line is the only record
    of who made a change (rv-security-routes-2, item 3).
    """
    _decision_log.info(
        "security_policy_decision gate=%s action=%s outcome=%s auth_method=%s "
        "caller_digest=%s request_id=%s",
        gate,
        action,
        outcome,
        caller.auth_method.value if caller is not None else "none",
        caller_identity_digest(caller) if caller is not None else "none",
        get_correlation_id(),
    )
