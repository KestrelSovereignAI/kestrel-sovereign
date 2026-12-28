"""Who decides a pending approval in a test that plays a person deciding it.

Every decision names its decider (rv-security-routes-3): the approval route's
caller, the caller who typed the command, or a private-channel tap. A test
that stands for the Sovereign clicking Approve passes :data:`SOVEREIGN_DECIDER`;
one that stands for a typed ``!security-approve`` runs the tool inside
:func:`typed_command`.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional

from kestrel_sovereign.auth import CallerContext, typed_command_scope
from kestrel_sovereign.llm.provider_policy import command_authored_scope

#: The Sovereign at the console, holding the host key.
SOVEREIGN_DECIDER = CallerContext.sovereign()


@contextmanager
def typed_command(skill_id: str, caller: Optional[CallerContext] = SOVEREIGN_DECIDER) -> Iterator[None]:
    """Run the ``skill_id`` tool as the typed command ``caller`` entered."""
    with command_authored_scope(skill_id), typed_command_scope(caller):
        yield
