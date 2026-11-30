"""Whether a graph node id names its agent: one matcher, in Python and SQL (#4257).

Five families of graph node ids carry the complete DID of the agent that wrote
them: ``{family}:{agent}:{s}``. A DID holds colons, and one DID can extend
another: ``did:test:a`` and ``did:test:a:b`` are two agents, and B's
``message:did:test:a:b:7`` begins with A's ``message:did:test:a:``. Matching
by prefix would read it as A's row ``b:7``.

An id therefore names an agent only when, compared whole, ``s`` is non-empty
and holds no ``:``. :func:`scoped_id_suffix` is that rule in Python and
:func:`scoped_id_sql` is its SQL twin; both answer the same question for the
same id, so a read and a migration cannot disagree about whose a node is.
"""

from __future__ import annotations

import re
from typing import Any, Optional

#: The id families whose writers put the agent's DID between the prefix and
#: the suffix.
SCOPED_ID_PREFIXES = ("message:", "concept:", "action:", "decision:", "graduation:")

#: Families whose suffix is a token the code generates and that never holds a
#: ``:``: a conversation row id (``message:``), 12 or 16 hex digits
#: (``action:``), a 14-digit UTC timestamp (``graduation:``).
TOKEN_SUFFIX_PREFIXES = ("message:", "action:", "graduation:")

#: Families whose suffix can hold a ``:``: a strategy decision is
#: ``decision:{agent}:strategy:{hex}`` and a concept's suffix is its free-text
#: label. For these an id cannot tell ``{X}`` with suffix ``b:foo`` from
#: ``{X}:b`` with suffix ``foo``, so it names no owner when both agents exist.
FREE_SUFFIX_PREFIXES = ("concept:", "decision:")

_PREFIX_SHAPE = re.compile(r"[a-z_]+:")


def scoped_id_suffix(node_type: str, agent_id: str, node_id: Any) -> Optional[str]:
    """``s`` when ``node_id`` is exactly ``{node_type}:{agent_id}:{s}``, else ``None``.

    ``s`` is non-empty and holds no ``:``, so the agent part of an id is all
    of it between the type and the last ``:``, compared whole. A DID holds
    colons, and one DID can begin with another: ``did:web:example.com`` and
    ``did:web:example.com:user:alice`` are two agents. Matching by prefix
    would read the second's ``message:did:web:example.com:user:alice:7`` as
    the first's row ``user:alice:7``; compared whole, an id names at most one
    agent. Anything else, including a non-string id, fails closed (C1,
    au-batch-11-28-1).
    """
    if not isinstance(node_id, str) or not isinstance(agent_id, str) or not agent_id:
        return None
    head, separator, suffix = node_id.rpartition(":")
    if not separator or not suffix or head != f"{node_type}:{agent_id}":
        return None
    return suffix


def _prefix_literal(prefix: str) -> str:
    """``prefix`` as a SQL string literal; only an id-family prefix is accepted."""
    if not isinstance(prefix, str) or not _PREFIX_SHAPE.fullmatch(prefix):
        raise ValueError(f"not a graph node id family prefix: {prefix!r}")
    return f"'{prefix}'"


def scoped_id_head_sql(*, node_id: str, prefix: str, agent_id: str) -> str:
    """SQL true when ``node_id`` begins ``prefix || agent_id || ':'``.

    ``node_id`` and ``agent_id`` are SQL expressions; ``prefix`` is one of the
    family prefixes. The comparison is by exact length rather than ``LIKE``,
    so ``%`` and ``_`` in a DID are not wildcards. This is only where an id
    *could* name ``agent_id``; :func:`scoped_id_sql` is whether it does.
    """
    literal = _prefix_literal(prefix)
    return (
        f"substr({node_id}, 1, {len(prefix)} + length({agent_id}) + 1) "
        f"= {literal} || {agent_id} || ':'"
    )


def scoped_id_remainder_sql(
    backend_type: str, *, node_id: str, prefix: str, agent_id: str
) -> str:
    """SQL true when what follows ``prefix || agent_id || ':'`` is non-empty and colon-free.

    Meaningful only where :func:`scoped_id_head_sql` holds. ``strpos`` on
    PostgreSQL, ``instr`` on SQLite (the dialect every other backend is given,
    as in the rest of the schema code).
    """
    _prefix_literal(prefix)
    position = "strpos" if backend_type == "postgres" else "instr"
    head_length = f"({len(prefix)} + length({agent_id}) + 1)"
    return (
        f"(length({node_id}) > {head_length} "
        f"AND {position}(substr({node_id}, {head_length} + 1), ':') = 0)"
    )


def scoped_id_sql(
    backend_type: str, *, node_id: str, prefix: str, agent_id: str
) -> str:
    """SQL twin of :func:`scoped_id_suffix`.

    True exactly when ``node_id = prefix || agent_id || ':' || s`` with ``s``
    non-empty and holding no ``:`` and ``agent_id`` non-empty: the head
    compared by exact length (:func:`scoped_id_head_sql`), then a length check
    and ``instr``/``strpos`` on the remainder
    (:func:`scoped_id_remainder_sql`). No ``LIKE``. ``node_id`` and
    ``agent_id`` are SQL expressions; ``prefix`` is a family prefix.
    """
    operands = dict(node_id=node_id, prefix=prefix, agent_id=agent_id)
    return (
        f"(length({agent_id}) > 0 "
        f"AND {scoped_id_head_sql(**operands)} "
        f"AND {scoped_id_remainder_sql(backend_type, **operands)})"
    )
