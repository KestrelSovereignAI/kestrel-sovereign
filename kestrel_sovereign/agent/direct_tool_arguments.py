"""Argument check for direct tool calls (#3396).

A direct tool is one ``AgentTool`` called with the model's arguments as
keyword arguments: a promoted ``@tool`` method, an unpromoted one resolved
straight off its feature, or a dynamically mounted tool such as an MCP
server's. A feature's subagent dispatcher takes ``task`` and ``context``,
and callers carry those two names over to direct tools by habit. A ``@tool``
method that does not declare them raised ``TypeError`` before it ran
(``shell() got an unexpected keyword argument 'context'``), losing whatever
else the call asked for, such as ``capture_output``.

Every direct-tool dispatch path applies these rules, here and nowhere else.
An argument the tool's schema accepts always passes through, coerced to its
declared type when the tool's wrapper coerces it (see below). For an argument
it does not accept:

* ``task`` and ``context`` are dropped when the call also carries what the
  tool needs. They are orchestration arguments, not data.
* A call they would leave incomplete is refused instead (#3571): one that
  supplies a parameter-taking tool nothing else, or one missing a required
  parameter. Callers write the request itself into them
  (``get_github_issue_comments(context="issue_number=3552")``), so dropping
  them ran the tool without it: a required parameter failed as missing although
  the call had named it, and an optional one silently took its default
  (``git_log`` read the wrong repository). The error names the missing
  required parameters and the tool's parameters.
* Any other name refuses the call, with an error naming the tool's
  parameters and the nearest one when a close match exists. It is never
  dropped: a misspelt argument must not run the tool with a default.

Which names a tool accepts is decided by its original schema wherever it has
one, never by a list derived from it. An original schema is a JSON Schema and
means what JSON Schema says. It accepts every name in ``properties`` and
every name a ``patternProperties`` pattern matches. When
``additionalProperties`` is anything but ``false`` (``true``, absent, or a
schema object), it accepts every other name too, and validating those is the
tool's job. A tool carries its original schema in one of two places:

* ``input_schema`` (or ``inputSchema``) on the tool itself, for a proxy whose
  ``schema.parameters`` list was derived from it, such as an isolated
  feature's tool. That list keeps ``properties`` and loses
  ``additionalProperties`` and ``patternProperties``, so it is never consulted
  for such a tool. A proxy whose service advertised no schema object passes
  its arguments unchanged.
* ``schema.parameters`` itself, as an MCP server's tool carries it.

Only a tool with no original schema is judged by its ``ToolSchema`` parameter
list, and that list is closed: it is generated from a native ``@tool``
method's signature, which takes nothing else. A tool with neither is passed
its arguments unchanged, because nothing says what it accepts. Which
parameters are required comes from the same place: a JSON Schema's
``required`` list, or each listed parameter's ``required`` flag.

A server's pattern is never run as a regular expression: ``(?:x?){4000000000}``
exhausts memory matching even ``task``, and ``^(a+)+$`` backtracks for
minutes on a long name the model chose, all on the event loop. Patterns are
compared with ``task`` and ``context`` only, and only a literal one,
optionally anchored with ``^`` and ``$`` (``^x-``, ``^context$``), is
evaluated, by string comparison. A generic name that any other pattern might
match passes through, and so does any other name a closed schema leaves to
its patterns. The tool validates them.

A tool wrapping a native ``@tool`` method has its accepted arguments coerced
to the types the method declares, by the SDK's ``coerce_tool_arguments``: the
same function and parameters its wrapper applies when it runs (#3921). A model
may send an integer as ``"30"``. Coercing it here, before PRE_TOOL_USE, means
the hooks authorize, and the audit records, the binding the tool runs with. A
value that cannot be coerced refuses the call with the wrapper's message,
naming the parameter and the type it expects. Any other tool's ``execute``
receives its arguments as sent, so they are not coerced here either: doing so
would change what it runs with, not only when. A PRE_TOOL_USE hook that
rewrites an argument to a value the wrapper would still coerce has the call
refused (``hook_rewrite_argument_error``): the hooks after it authorized a
binding the tool would not run with.
"""

from __future__ import annotations

import difflib
import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

from kestrel_sdk.tools import ToolParameter, coerce_tool_arguments
from kestrel_sdk.tools.result import ToolResult

logger = logging.getLogger(__name__)

#: Orchestration arguments a feature's subagent dispatcher takes. A direct
#: tool whose schema does not accept one has it dropped rather than refused,
#: unless dropping it would leave the call incomplete.
GENERIC_ORCHESTRATION_ARGUMENTS = frozenset({"task", "context"})

# Argument names come from the model and are echoed back to it, so a
# pathological name, or a pathological number of them, is bounded rather than
# repeated whole.
_ARGUMENT_NAME_REPR_LIMIT = 64
_MAX_NAMED_ARGUMENTS = 10

#: Characters with a meaning in an ECMA-262 regular expression. A pattern
#: with none of them inside its optional ``^``/``$`` anchors is a literal.
_REGEX_SYNTAX = frozenset("\\.^$*+?()[]{}|")

#: Where a proxy tool carries the JSON Schema its parameter list was derived
#: from (``IsolatedFeatureTool.input_schema``). Both spellings the isolated
#: feature wire protocol accepts.
_RAW_SCHEMA_ATTRIBUTES = ("input_schema", "inputSchema")
_NOT_CARRIED = object()


@dataclass(frozen=True)
class _DeclaredParameters:
    """The argument names a tool's schema accepts."""

    names: Tuple[str, ...]
    #: The names accepted beyond ``names``: ``None`` accepts every name;
    #: otherwise the ``patternProperties`` patterns that admit one.
    patterns: Optional[Tuple[str, ...]]
    #: The names a call must supply.
    required: Tuple[str, ...]
    _listed: FrozenSet[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_listed", frozenset(self.names))

    def accepts(self, name: Any) -> bool:
        """Whether the schema accepts ``name``, or might.

        Only a generic name is compared with ``patterns`` (see the module
        docstring); any other name a pattern might admit is left to the tool.
        """
        if name in self._listed or self.patterns is None:
            return True
        if not self.patterns:
            return False
        if isinstance(name, str) and name in GENERIC_ORCHESTRATION_ARGUMENTS:
            return any(
                _literal_pattern_matches(pattern, name) is not False
                for pattern in self.patterns
            )
        return True


def _literal_pattern_matches(pattern: str, name: str) -> Optional[bool]:
    """Whether ``pattern`` matches ``name``; ``None`` when it is not a literal.

    JSON Schema patterns are unanchored, so an unanchored literal matches
    anywhere in the name.
    """
    anchored_start = pattern.startswith("^")
    body = pattern[1:] if anchored_start else pattern
    anchored_end = body.endswith("$")
    if anchored_end:
        body = body[:-1]
    if not _REGEX_SYNTAX.isdisjoint(body):
        return None
    if anchored_start and anchored_end:
        return name == body
    if anchored_start:
        return name.startswith(body)
    if anchored_end:
        return name.endswith(body)
    return body in name


def _pattern_properties(pattern_properties: Any) -> Optional[Tuple[str, ...]]:
    """A closed schema's ``patternProperties`` patterns.

    ``None`` when they cannot be read: the schema then admits names this
    check cannot identify, so it accepts every name and leaves refusing one
    to the tool.
    """
    if not pattern_properties:
        return ()
    if not isinstance(pattern_properties, dict):
        return None
    patterns = tuple(pattern_properties)
    if not all(isinstance(pattern, str) for pattern in patterns):
        return None
    return patterns


def _json_schema_required(required: Any) -> Tuple[str, ...]:
    """A JSON-Schema object's ``required`` names.

    Empty when they cannot be read: nothing is then refused on their account,
    and the tool reports what it is missing itself.
    """
    if not isinstance(required, (list, tuple)):
        return ()
    if not all(isinstance(name, str) for name in required):
        return ()
    return tuple(required)


def _json_schema_parameters(schema: Dict[str, Any]) -> Optional[_DeclaredParameters]:
    """The names a JSON-Schema object accepts, or ``None`` when unknowable."""
    properties = schema.get("properties")
    names = tuple(properties) if isinstance(properties, dict) else ()
    if not all(isinstance(name, str) for name in names):
        return None
    required = _json_schema_required(schema.get("required"))
    if schema.get("additionalProperties") is not False:
        return _DeclaredParameters(names=names, patterns=None, required=required)
    return _DeclaredParameters(
        names=names,
        patterns=_pattern_properties(schema.get("patternProperties")),
        required=required,
    )


def _carried_json_schema(tool: Any) -> Any:
    """The original JSON Schema a proxy ``tool`` carries.

    ``None`` when the tool carries the slot empty, and ``_NOT_CARRIED`` when
    it has no such slot. Only a dict or ``None`` counts as the slot: a test
    double that answers every attribute does not carry one.
    """
    values = [
        getattr(tool, attribute, _NOT_CARRIED) for attribute in _RAW_SCHEMA_ATTRIBUTES
    ]
    for value in values:
        if isinstance(value, dict):
            return value
    return None if any(value is None for value in values) else _NOT_CARRIED


def _declared_parameter_source(tool: Any) -> Any:
    original = _carried_json_schema(tool)
    if original is not _NOT_CARRIED:
        return original
    return getattr(getattr(tool, "schema", None), "parameters", None)


def _declared_parameters(parameters: Any) -> Optional[_DeclaredParameters]:
    """The parameters a declaration advertises, or ``None`` when unknowable."""
    if isinstance(parameters, (list, tuple)):
        names = tuple(getattr(parameter, "name", None) for parameter in parameters)
        if not all(isinstance(name, str) for name in names):
            return None
        # ``is True``: a test double answers every attribute with a truthy mock.
        required = tuple(
            parameter.name
            for parameter in parameters
            if getattr(parameter, "required", False) is True
        )
        return _DeclaredParameters(names=names, patterns=(), required=required)
    if isinstance(parameters, dict):
        return _json_schema_parameters(parameters)
    return None


def _wrapper_coerced_parameters(tool: Any) -> Optional[List[ToolParameter]]:
    """The parameters ``tool``'s own wrapper coerces against, or ``None``.

    A tool wrapping a native ``@tool`` method (Core's ``DynamicTool`` or the
    SDK's) coerces its arguments to the method's ``_tool_schema`` parameters
    when it runs. ``None`` for any other tool: its ``execute`` receives the
    arguments as they are, so coercing them here would change what it runs
    with rather than only when the coercion happens.
    """
    schema = getattr(getattr(tool, "func", None), "_tool_schema", None)
    if not isinstance(schema, dict):
        return None
    parameters = schema.get("parameters")
    if not isinstance(parameters, list):
        return None
    if not all(isinstance(parameter, ToolParameter) for parameter in parameters):
        return None
    return parameters


def tool_argument_contract(tool: Any) -> tuple:
    """Sources for parameter admission and wrapper coercion, for snapshotting."""
    source = _declared_parameter_source(tool)
    declared = _declared_parameters(source)
    coerced = _wrapper_coerced_parameters(tool)
    return (
        source if isinstance(source, dict) else None,
        (declared.names, declared.required, declared.patterns) if declared is not None else None,
        None if coerced is None else tuple(
            (parameter.name, parameter.type, parameter.nullable) for parameter in coerced
        ),
    )


def coerce_declared_tool_arguments(
    tool_name: str,
    tool: Any,
    arguments: Dict[str, Any],
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Coerce ``arguments`` as ``tool``'s own wrapper will, before it runs.

    Type coercion applies only to native ``@tool`` wrappers. Every dictionary
    is detached before approval, including tools that need no coercion, so a
    caller cannot change its nested values while the hook chain is awaiting.

    Returns:
        ``(arguments, error)`` as :func:`kestrel_sdk.tools.coerce_tool_arguments`
        does. ``error`` names the parameter and the type it expects, and a
        refused call gets the supplied values back. The returned dictionary
        owns its values even when they already had their declared types.
    """
    if isinstance(arguments, dict):
        arguments = deepcopy(arguments)
    declared = _declared_parameters(_declared_parameter_source(tool))
    if declared is not None and isinstance(arguments, dict) and any(
        name not in arguments for name in declared.required
    ):
        return arguments, _incomplete_call_error(tool_name, (), arguments, declared)
    parameters = _wrapper_coerced_parameters(tool)
    if parameters is None or not isinstance(arguments, dict):
        return arguments, None
    coerced, error = coerce_tool_arguments(tool_name, parameters, arguments)
    if error is None and all(coerced[name] is value for name, value in arguments.items()):
        return arguments, None
    return coerced, error


def refused_tool_result(tool_name: str, error: str) -> Dict[str, Any]:
    """The result a native ``@tool`` wrapper returns for arguments it refuses.

    ``ToolResult.failed(error)`` naming the tool, as the SDK's wrapper builds
    it, so a call refused before it reaches the wrapper fails exactly as one
    the wrapper refused.
    """
    refused = ToolResult.failed(error).to_dict()
    refused["tool"] = tool_name
    return refused


class ToolArgumentRewriteError(ValueError):
    """A PRE_TOOL_USE hook rewrote a call's arguments to another binding."""


def hook_rewrite_argument_error(
    tool_name: str,
    tool: Any,
    arguments: Dict[str, Any],
) -> Optional[str]:
    """Refuse a PRE_TOOL_USE rewrite the tool's own wrapper would coerce.

    A dispatch path coerces a call before its PRE_TOOL_USE hooks run (see the
    module docstring), so a hook that leaves the arguments alone leaves them
    in their declared types. A hook may still rewrite ``limit`` to ``"7"``,
    by MODIFY or by mutating ``tool_input`` in place: every hook after it
    authorizes ``"7"``, the audit records it, and the wrapper would run the
    tool with ``7``. Coercing the rewrite here would not help, since those
    hooks have already decided on the string. So such a call must not run
    (#3921). ``arguments`` are the call's arguments once its hooks have run:
    the MODIFY rewrite, else the threaded ``tool_input``, checked whether or
    not a hook returned a rewrite.

    Returns:
        ``None`` when the tool runs with exactly ``arguments`` (always for a
        tool whose wrapper does not coerce); otherwise why the call must not
        run, naming the parameters and their declared types but not their
        rewritten values.
    """
    parameters = _wrapper_coerced_parameters(tool)
    if parameters is None or not isinstance(arguments, dict):
        return None
    # This is validation of the already owned approved binding. Use the
    # wrapper's coercer directly so ownership copies are not mistaken for
    # coercion of the values the hooks authorized.
    coerced, error = coerce_tool_arguments(tool_name, parameters, arguments)
    if error is not None:
        return f"{error}. A PRE_TOOL_USE hook rewrote the arguments; the call did not run"
    if all(coerced[name] is value for name, value in arguments.items()):
        return None
    declared = {
        parameter.name: parameter.type
        for parameter in _wrapper_coerced_parameters(tool)
    }
    retyped = ", ".join(
        f"{name!r} (declared {declared[name]!r})"
        for name, value in arguments.items()
        if coerced[name] is not value
    )
    return (
        f"{tool_name}: a PRE_TOOL_USE hook rewrote {retyped} to a value of "
        "another type. The call did not run: the hooks authorized arguments "
        "other than the ones it would run with"
    )


def _render_name(name: Any) -> str:
    rendered = repr(name)
    if len(rendered) > _ARGUMENT_NAME_REPR_LIMIT:
        rendered = f"{rendered[:_ARGUMENT_NAME_REPR_LIMIT]}..."
    return rendered


def _abbreviates(short: str, name: str) -> bool:
    """Whether ``short`` is ``name`` with letters left out (``cmd``, ``command``)."""
    if len(short) < 3 or len(short) >= len(name) or short[0] != name[0]:
        return False
    remaining = iter(name)
    return all(char in remaining for char in short)


def _closest_parameter(name: str, candidates: Sequence[str]) -> Optional[str]:
    """The parameter ``name`` most likely meant, or ``None``.

    An abbreviation wins over spelling similarity: by similarity alone
    ``cmd`` is nearer ``cwd`` than ``command``.
    """
    abbreviated = [candidate for candidate in candidates if _abbreviates(name, candidate)]
    if abbreviated:
        return difflib.get_close_matches(name, abbreviated, n=1, cutoff=0.0)[0]
    matches = difflib.get_close_matches(name, candidates, n=1)
    return matches[0] if matches else None


def _unknown_arguments_error(
    tool_name: str,
    unknown: Sequence[str],
    declared: Sequence[str],
    supplied: FrozenSet[Any],
) -> str:
    # A parameter the call already supplied is not what a misspelling meant.
    candidates = [name for name in declared if name not in supplied]
    described = []
    for name in unknown[:_MAX_NAMED_ARGUMENTS]:
        # JSON keys are strings; an in-process caller's need not be.
        match = _closest_parameter(name, candidates) if isinstance(name, str) else None
        hint = f" (did you mean {match!r}?)" if match else ""
        described.append(f"{_render_name(name)}{hint}")
    if len(unknown) > _MAX_NAMED_ARGUMENTS:
        described.append(f"and {len(unknown) - _MAX_NAMED_ARGUMENTS} more")
    noun = "argument" if len(unknown) == 1 else "arguments"
    valid = ", ".join(declared) if declared else "none (call it with no arguments)"
    return (
        f"{tool_name} does not accept {noun} {', '.join(described)}. "
        f"Valid parameters: {valid}."
    )


def _incomplete_call_error(
    tool_name: str,
    dropped: Sequence[str],
    kept: Dict[str, Any],
    declared: _DeclaredParameters,
) -> Optional[str]:
    """Why the call would be incomplete without ``dropped``, or ``None``.

    Incomplete means a required parameter is missing, or a tool that takes
    parameters would get none.
    """
    missing = [name for name in dict.fromkeys(declared.required) if name not in kept]
    if not missing and (kept or not declared.names):
        return None
    dropped_names = " or ".join(repr(name) for name in dropped)
    described = "what it described" if len(dropped) == 1 else "what they described"
    # A JSON Schema may require a name its ``properties`` do not list. Never
    # empty here: something is missing, or the tool lists parameters.
    valid = ", ".join(dict.fromkeys(declared.names + declared.required))
    if missing:
        noun = "argument" if len(missing) == 1 else "arguments"
        return (
            f"{tool_name} is missing required {noun} "
            f"{', '.join(repr(name) for name in missing)}. "
            + (f"It does not accept {dropped_names}, so {described} was not passed: "
               if dropped else "")
            + f"send each value as its own parameter. Valid parameters: {valid}."
        )
    return (
        f"{tool_name} does not accept {dropped_names}, so {described} was not "
        f"passed: send each value as its own parameter, or call {tool_name} "
        f"with no arguments for its defaults. Valid parameters: {valid}."
    )


def normalize_direct_tool_arguments(
    tool_name: str,
    tool: Any,
    arguments: Dict[str, Any],
) -> Tuple[Dict[str, Any], Optional[str]]:
    """Apply the direct-tool argument rules to one call.

    Returns:
        ``(arguments, error)``. ``error`` is ``None`` when the call may run
        with the returned arguments, coerced to their declared types;
        otherwise it names the arguments the schema does not accept or the
        call is missing, and the tool's parameters, or the parameter whose
        value is not of its declared type, and the call must not run. A
        refused call gets back the arguments it supplied.
    """
    declared = _declared_parameters(_declared_parameter_source(tool))
    if declared is None or not isinstance(arguments, dict):
        return coerce_declared_tool_arguments(tool_name, tool, arguments)
    rejected = [name for name in arguments if not declared.accepts(name)]
    if not rejected:
        return coerce_declared_tool_arguments(tool_name, tool, arguments)

    unknown = [
        name for name in rejected if name not in GENERIC_ORCHESTRATION_ARGUMENTS
    ]
    if unknown:
        return arguments, _unknown_arguments_error(
            tool_name, unknown, declared.names, frozenset(arguments)
        )

    kept = {name: value for name, value in arguments.items() if name not in rejected}
    incomplete = _incomplete_call_error(tool_name, rejected, kept, declared)
    if incomplete is not None:
        return arguments, incomplete

    coerced, error = coerce_declared_tool_arguments(tool_name, tool, kept)
    if error is not None:
        return arguments, error
    logger.info(
        "[DIRECT-TOOL] %s: dropped undeclared orchestration argument(s) %s",
        tool_name,
        ", ".join(sorted(rejected)),
    )
    return coerced, None
