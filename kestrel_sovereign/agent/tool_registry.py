"""
Dynamic tool registry mixin for KestrelAgent.

Extracted from kestrel_agent.py — manages the tool catalog exposed to the
orchestrator LLM, including feature dispatcher tools and directly-promoted
individual tools with LRU eviction.
"""

import asyncio
import dis
import hashlib
import logging
import re
import time
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field, fields
from functools import lru_cache, partial
from pathlib import PosixPath, PurePath, PurePosixPath, PureWindowsPath, WindowsPath
from types import FunctionType, MemberDescriptorType, MethodType
from typing import Any, Callable, Collection, Dict, List
from uuid import uuid4

from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown

from kestrel_sdk.tools import GovernedToolBinding, NativeAction, NativeActionContext, ToolSchema
from kestrel_sdk.tools.base import ToolParameter
from kestrel_sovereign.tools.native_action import capture_native_actions, snapshot_action_context

from kestrel_sovereign.agent.tool_allowlist import (
    KnownToolNames,
    bump_registry_generation,
    names_held_by_live_turn,
    registry_generation,
)
from kestrel_sovereign.tools.result_contract import enforce_tool_result_contract
from kestrel_sovereign.tools.execution_outcome import TOOL_OUTCOME_UNCONFIRMED


_activation_mount_origin = ContextVar("activation_mount_origin", default=None)


@contextmanager
def _activation_tool_mount_scope(host, feature):
    """Attribute tool mounts to their lifecycle owner even when names differ."""
    reset = _activation_mount_origin.set((host, feature, feature._kestrel_activation_token))
    try:
        yield
    finally:
        _activation_mount_origin.reset(reset)


def _activating_mount_feature(host):
    origin = _activation_mount_origin.get()
    if origin is not None:
        owner, feature, activation = origin
        if (host is owner and feature._kestrel_activation_pending
                and feature._kestrel_activation_token is activation):
            return feature
    return None


def _require_original_feature_registration(host, feature, *, registered, activation_token):
    """Validate the original Feature and its runtime activation."""
    if (getattr(feature, "agent", None) is not host
            or getattr(feature, "enabled", True) is not True
            or getattr(feature, "_kestrel_activation_pending", False) is True
            or getattr(feature, "_kestrel_activation_token", None) is not activation_token
            or (registered and not any(value is feature
                for value in getattr(host, "features", {}).values()))):
        raise ResourceConflict("Original feature ownership or registration changed")


def _capture_tool_feature_registration(host, tool, feature=None, *, tool_name=None,
                                       require_registered=False, for_binding=False,
                                       from_catalog=False, catalog_snapshots=None,
                                       catalog_resolver=None, permission_key=None,
                                       confirm_catalog_selection=False, mounted_contract=None,
                                       mounted_bindings=None):
    """Retain the exposing Feature, mount owner, and wrapper's bound Feature.

    A plain mounted tool has no Feature, but its direct-tool entry and owner
    batch still identify the selected registration. A loaded Feature must also
    remain in its original host's feature map.

    A mounted binding is reusable after its activation commits. An invocation
    selected before commit must never use approvals from that partial activation.
    """
    direct_name = tool_name if tool_name is not None else (
        getattr(tool, "name", None) if tool is not None else None
    )
    direct_tools = getattr(host, "_direct_tools", {})
    direct_selected = (tool is not None and direct_name is not None
                       and direct_tools.get(direct_name) is tool)
    direct_owner = host._tool_to_feature.get(direct_name) if direct_selected else None
    direct_batch = host._explored_features.get(direct_owner) if direct_selected else None
    mounted_feature = direct_batch.feature if isinstance(direct_batch, _OwnerRegistration) else None
    attached = getattr(tool, "feature", None)
    originals = []
    for selected, required in ((mounted_feature, True),
                               (feature, require_registered), (attached, False)):
        if selected is not None and not any(value is selected for value, _, _ in originals):
            pending = getattr(selected, "_kestrel_activation_pending", False) is True
            if pending and not for_binding:
                def require_committed_selection():
                    raise ResourceConflict("Tool was selected before feature activation committed")

                return require_committed_selection
            registered = required or pending or any(
                value is selected for value in getattr(host, "features", {}).values())
            activation_token = (direct_batch.feature_activation if selected is mounted_feature
                                else getattr(selected, "_kestrel_activation_token", None))
            originals.append((selected, registered, activation_token))
    if not originals and not direct_selected:
        def require_stable_selection():
            raise ResourceConflict("Selected tool has no stable registration")

        return require_stable_selection
    originals = tuple(originals)
    if tool is not None and (direct_selected or not from_catalog) and mounted_contract is None:
        mounted_contract = _tool_execution_contract(tool, concrete=True)
    if mounted_bindings is None and tool is not None and mounted_contract is not None:
        mounted_bindings = _wrapper_bindings(tool, include_execution_state=False)
    require_catalog = (_capture_feature_catalog_tool(
        host, feature, tool, catalog_snapshots, catalog_resolver, confirm_catalog_selection)
        if from_catalog else None)
    if confirm_catalog_selection and require_catalog is None:
        return None

    def require_current():
        if direct_selected and (
            host._direct_tools.get(direct_name) is not tool
            or host._tool_to_feature.get(direct_name) != direct_owner
            or host._explored_features.get(direct_owner) is not direct_batch
        ):
            raise ResourceConflict("Original direct tool registration changed")
        if mounted_contract is not None and (
            _tool_execution_contract(tool, concrete=True) != mounted_contract
            or _wrapper_bindings(tool, include_execution_state=False) != mounted_bindings
        ):
            if direct_selected:
                raise ResourceConflict("Original direct tool registration changed")
            raise ResourceConflict("Original tool registration changed")
        if permission_key is not None and host._security_feature_name_for_tool(direct_name) != permission_key:
            raise ResourceConflict("Original direct tool permission key changed")
        for selected, registered, activation_token in originals:
            _require_original_feature_registration(host, selected, registered=registered,
                activation_token=activation_token)
        if attached is not None and getattr(tool, "feature", None) is not attached:
            raise ResourceConflict("Original concrete tool feature changed")
        if attached is not None and getattr(tool, "name", None) in getattr(
            attached, "disabled_skills", ()
        ):
            raise ResourceConflict("Original concrete tool registration changed")
        if require_catalog is not None:
            require_catalog()

    return require_current


def _tool_implementation(tool, *, concrete):
    """Snapshot both the execution boundary and any separately bound delegate."""
    declared = getattr(tool, "func", None)
    return (
        _callable_binding(getattr(tool, "execute", None), tool, stable=concrete,
                          include_dispatch_values=not concrete,
                          include_scalar_captures=concrete),
        (_callable_binding(declared, tool, stable=concrete,
                           include_dispatch_values=not concrete,
                           include_scalar_captures=concrete)
         if declared is not None else None),
    )


def _callable_binding(execute, tool, *, stable, include_dispatch_values=False,
                      include_scalar_captures=False):
    applications = []
    while isinstance(execute, partial):
        applications.append(_freeze_binding((execute.args, execute.keywords),
            wrapper=None if stable else tool))
        execute = execute.func
    function = getattr(execute, "__func__", execute)
    receiver = getattr(execute, "__self__", None)
    wrapper_class = type(tool)
    stable = stable or (receiver is not None and receiver is not tool and receiver is not wrapper_class)
    freeze = partial(_freeze_binding, retain_containers=True, wrapper=None if stable else tool)
    if isinstance(function, FunctionType):
        fields = freeze(_wrapper_method_fields(
            function, wrapper_class.__mro__, include_execution_state=False,
            include_dispatch_values=include_dispatch_values,
            include_scalar_captures=include_scalar_captures,
            wrapper=None if stable else tool,
        ))
        implementation = (_BindingReference(function), fields) if stable else fields
    else:
        implementation = _BindingReference(function)
    if not stable and receiver is tool:
        binding = _WRAPPER_SELF
    elif not stable and receiver is wrapper_class:
        binding = _WRAPPER_CLASS
    else:
        binding = _BindingReference(receiver)
    return implementation, binding, applications


@dataclass(eq=False, frozen=True, repr=False)
class _BindingReference:
    value: object

    def __eq__(self, other):
        return isinstance(other, _BindingReference) and self.value is other.value


@dataclass(eq=False, frozen=True, repr=False)
class _ContainerBinding:
    value: object
    snapshot: tuple

    def __eq__(self, other):
        return (isinstance(other, _ContainerBinding)
                and (self.snapshot == other.snapshot if self.value is not other.value
                     else _executable_binding_entries(self.snapshot)
                     == _executable_binding_entries(other.snapshot)))


@dataclass(eq=False, frozen=True, repr=False)
class _SetBinding:
    members: tuple

    def __eq__(self, other):
        if not isinstance(other, _SetBinding) or len(self.members) != len(other.members):
            return False
        remaining = list(other.members)
        for member in self.members:
            match = next((index for index, candidate in enumerate(remaining)
                          if member == candidate), None)
            if match is None:
                return False
            remaining.pop(match)
        return True


def _executable_binding_entries(value, path=()):
    """Select callable leaves from a retained mutable wrapper container."""
    if isinstance(value, _BindingReference):
        return {path: value} if callable(value.value) else {}
    if isinstance(value, _ContainerBinding):
        return _executable_binding_entries(value.snapshot, path)
    if isinstance(value, _SetBinding):
        delegates = tuple(entries for member in value.members
                          if (entries := _executable_binding_entries(member)))
        return {path: _SetBinding(delegates)} if delegates else {}
    if type(value) is dict:
        return {
            entry_path: binding
            for key, item in value.items()
            for entry_path, binding in _executable_binding_entries(item, (*path, key)).items()
        }
    if type(value) is tuple:
        if len(value) == 2 and value[0] in (dict, list, tuple, set, frozenset):
            return _executable_binding_entries(value[1], path)
        if value and value[0] is MethodType:
            return {path: value}
        if value and value[0] is partial:
            return {path: value}
    if type(value) in (tuple, list):
        return {
            entry_path: binding
            for index, item in enumerate(value)
            for entry_path, binding in _executable_binding_entries(item, (*path, index)).items()
        }
    return {}


_WRAPPER_SELF = object()
_WRAPPER_CLASS = object()


def _freeze_binding(value, ancestors=frozenset(), *, retain_containers=False, wrapper=None):
    """Retain opaque targets by identity and copy ordinary metadata by value."""
    if isinstance(value, (_BindingReference, _ContainerBinding, _SetBinding)):
        # Method fields already contain binding tokens. Rewrapping a token
        # would compare the temporary token's identity, not its target.
        return value
    if wrapper is not None and value is wrapper:
        return _WRAPPER_SELF
    kind = type(value)
    if kind in (str, bytes, bool, int, float, type(None)):
        return kind, value
    if kind in (PurePath, PurePosixPath, PureWindowsPath, PosixPath, WindowsPath):
        return kind, value
    if isinstance(value, MethodType):
        receiver = _WRAPPER_SELF if value.__self__ is wrapper else _BindingReference(value.__self__)
        return MethodType, _BindingReference(value.__func__), receiver
    if isinstance(value, ToolSchema):
        return _freeze_binding(value.to_openai_format(), ancestors)
    if id(value) in ancestors:
        return _BindingReference(value)
    seen = ancestors | {id(value)}

    if kind is ToolParameter:
        return kind, tuple(_freeze_binding(getattr(value, field.name), seen)
                           for field in fields(ToolParameter))

    def freeze(item):
        return _freeze_binding(item, seen, retain_containers=retain_containers, wrapper=wrapper)

    if isinstance(value, partial):
        # A partial is an executable delegate whose mutable keywords can
        # redirect a selected call without changing the partial's identity.
        return (partial, freeze(value.func),
                _freeze_binding(value.args, seen, wrapper=wrapper),
                _freeze_binding(value.keywords, seen, wrapper=wrapper))
    if isinstance(value, dict) and all(type(key) is str for key in value):
        snapshot = dict, {key: freeze(item) for key, item in value.items()}
    elif kind in (list, tuple):
        snapshot = kind, tuple(freeze(item) for item in value)
    elif kind in (set, frozenset):
        snapshot = kind, _SetBinding(tuple(freeze(item) for item in value))
    else:
        return _BindingReference(value)
    return _ContainerBinding(value, snapshot) if retain_containers else snapshot


_EMPTY_CLOSURE_CELL = object()
_NONEXECUTABLE_CAPTURE = object()


def _loaded_local_names(instruction):
    """Decode ordinary and fused local loads in supported Python bytecode."""

    if not instruction.opname.startswith("LOAD_FAST"):
        return ()
    return (instruction.argval if type(instruction.argval) is tuple
            else (instruction.argval,))


@lru_cache(maxsize=4096)
def _bytecode_instructions(code):
    """Cache immutable bytecode decoding without retaining live closures."""
    return tuple(dis.get_instructions(code))


def _subscript_mutation_sources(method, *, receiver=None, receiver_captures=frozenset()):
    """Find map writes and receiver fields only when bytecode proves targets.

    Unknown instructions clear the abstract stack, so an unfamiliar Python
    opcode can only remove a mutable-state exemption, never grant one.
    """
    fields, captures = {}, {}
    read_fields, written_fields = set(), set()
    stack = []
    for instruction in _bytecode_instructions(method.__code__):
        operation = instruction.opname
        if instruction.is_jump_target:
            stack.clear()
        if "JUMP" in operation or operation == "RETURN_VALUE":
            stack.clear()
            continue
        if operation in {"RESUME", "COPY_FREE_VARS", "NOP", "NOT_TAKEN"}:
            continue
        if operation.startswith("LOAD_FAST"):
            names = _loaded_local_names(instruction)
            stack.extend(("receiver",) if name == receiver else None for name in names)
        elif operation == "LOAD_DEREF":
            stack.append(("receiver",) if instruction.argval in receiver_captures
                         else ("capture", instruction.argval))
        elif operation in {"LOAD_CONST", "LOAD_SMALL_INT"}:
            stack.append(("literal", instruction.argval))
        elif operation in {"LOAD_ATTR", "LOAD_METHOD"} and stack:
            source = stack.pop()
            if source == ("receiver",):
                read_fields.add(instruction.argval)
            stack.append(("field", instruction.argval)
                         if source == ("receiver",) else None)
        elif operation == "COPY" and len(stack) >= instruction.arg:
            stack.append(stack[-instruction.arg])
        elif operation == "DUP_TOP" and stack:
            stack.append(stack[-1])
        elif operation == "DUP_TOP_TWO" and len(stack) >= 2:
            stack.extend(stack[-2:])
        elif operation == "SWAP" and len(stack) >= instruction.arg:
            stack[-1], stack[-instruction.arg] = stack[-instruction.arg], stack[-1]
        elif operation == "ROT_TWO" and len(stack) >= 2:
            stack[-2], stack[-1] = stack[-1], stack[-2]
        elif operation == "ROT_THREE" and len(stack) >= 3:
            stack[-3:] = [stack[-1], stack[-3], stack[-2]]
        elif (operation == "BINARY_OP" or operation.startswith("BINARY_")
              or operation.startswith("INPLACE_")) and len(stack) >= 2:
            stack[-2:] = [None]
        elif operation == "CALL":
            # A simple assignment evaluates its value before its target.
            # Keep the opaque return value so a later literal target/key pair
            # can still be proven; discard any earlier partial target stack.
            stack[:] = [None]
        elif operation == "STORE_SUBSCR":
            if len(stack) >= 3:
                target, key = stack[-2:]
                if (target is not None and key is not None
                        and key[0] == "literal" and type(key[1]) is str):
                    targets = fields if target[0] == "field" else captures
                    if target[0] in {"field", "capture"}:
                        targets.setdefault(target[1], set()).add(key[1])
                del stack[-3:]
            else:
                stack.clear()
        elif operation == "STORE_ATTR":
            if len(stack) >= 2 and stack[-1] == ("receiver",):
                written_fields.add(instruction.argval)
            if len(stack) >= 2:
                del stack[-2:]
            else:
                stack.clear()
        elif operation == "DELETE_ATTR":
            if stack and stack[-1] == ("receiver",):
                written_fields.add(instruction.argval)
            if stack:
                stack.pop()
        else:
            stack.clear()
    return fields, captures, read_fields, written_fields


def _dispatch_map_binding(value, mutable_keys):
    """Pin map dispatch values while allowing only known state keys to advance."""
    entries = tuple((key, _freeze_binding(item)) for key, item in value.items())
    if all(type(key) is str for key, _ in entries):
        selected = tuple((key, item) for key, item in entries
                         if key not in mutable_keys)
        full = dict, dict(entries)
    else:
        selected = tuple(
            (_freeze_binding(key), item)
            for key, item in entries if key not in mutable_keys
        )
        full = _SetBinding(tuple(
            (_freeze_binding(key), item) for key, item in entries
        ))
    identity = _BindingReference(value) if type(value) is not dict else None
    delegates = _executable_binding_entries(full) if mutable_keys else {}
    return type(value), identity, selected, delegates


def _mutable_state_map_binding(value, *, wrapper):
    """Keep cursor values mutable while pinning the map and its delegates."""

    delegates = []
    for key, item in value.items():
        if callable(item):
            delegates.append((
                _freeze_binding(key),
                _freeze_binding(item, retain_containers=True, wrapper=wrapper),
            ))
        elif type(item) not in (str, bytes, bool, int, float, type(None)):
            raise TypeError(
                "registration mutable state values must be scalar cursors or callable delegates"
            )
    return _BindingReference(value), _SetBinding(tuple(delegates))


def _dispatch_list_binding(value):
    """Pin list dispatch values while excluding in-flight worker handles."""

    return list, tuple(
        _freeze_binding(item) for item in value
        if not isinstance(item, asyncio.Future)
    )


def _append_only_list_uses(method, *, receiver=None, receiver_captures=frozenset()):
    """Prove list accesses are only built-in append and length observations.

    An unfamiliar access leaves the list as a selected dispatch input. This
    permits an execution history to grow without exempting indexed routes.
    """

    if method.__globals__.get("len", len) is not len:
        return {}
    instructions = _bytecode_instructions(method.__code__)
    uses = {}
    for index, instruction in enumerate(instructions):
        source = None
        length_offset = 1
        if (instruction.opname == "LOAD_DEREF"
                and instruction.argval not in receiver_captures):
            source = ("capture", instruction.argval)
        elif instruction.opname == "LOAD_ATTR" and index:
            preceding = instructions[index - 1]
            if ((_loaded_local_names(preceding)
                 and _loaded_local_names(preceding)[-1] == receiver)
                    or (preceding.opname == "LOAD_DEREF"
                        and preceding.argval in receiver_captures)):
                source = ("field", instruction.argval)
                length_offset = 2
        if source is None:
            continue
        following = instructions[index + 1] if index + 1 < len(instructions) else None
        before_length = (instructions[index - length_offset]
                         if index >= length_offset else None)
        append = (following is not None
                  and following.opname in {"LOAD_ATTR", "LOAD_METHOD"}
                  and following.argval == "append")
        length = (before_length is not None
                  and before_length.opname == "LOAD_GLOBAL"
                  and before_length.argval == "len")
        was_appended, was_safe = uses.get(source, (False, True))
        uses[source] = (was_appended or append, was_safe and (append or length))
    return uses


def _wrapper_method_fields(
    method, wrapper_classes, ancestors=frozenset(), *, include_execution_state=True,
    include_dispatch_values=False, include_scalar_captures=False, wrapper=None,
):
    """Retain wrapper code through decorators and normalize its own class cell."""
    captures = []
    seen = ancestors | {method}
    wrapped = getattr(method, "__wrapped__", None)
    written_captures = {
        instruction.argval for instruction in _bytecode_instructions(method.__code__)
        if instruction.opname in ("STORE_DEREF", "DELETE_DEREF")
    }
    subscript_captures = _subscript_mutation_sources(method)[1]
    list_uses = _append_only_list_uses(method)

    for name, cell in zip(method.__code__.co_freevars, method.__closure__ or ()):
        try:
            value = cell.cell_contents
        except ValueError:
            value = (_EMPTY_CLOSURE_CELL if include_execution_state
                     else _NONEXECUTABLE_CAPTURE)
        if name == '__class__' and any(value is cls for cls in wrapper_classes):
            value = (type, value.__module__, value.__qualname__)
        elif wrapper is not None and value is wrapper:
            value = _WRAPPER_SELF
        elif value is wrapped and isinstance(value, FunctionType) and value not in seen:
            value = _wrapper_method_fields(
                value, wrapper_classes, seen,
                include_execution_state=include_execution_state,
                include_dispatch_values=include_dispatch_values,
                include_scalar_captures=include_scalar_captures,
                wrapper=wrapper,
            )
        elif (not include_execution_state and type(value) is list
              and list_uses.get(("capture", name)) == (True, True)):
            value = _NONEXECUTABLE_CAPTURE
        elif not include_execution_state and not callable(value):
            frozen = _freeze_binding(value, retain_containers=True)
            if isinstance(value, Mapping):
                value = _dispatch_map_binding(value, subscript_captures.get(name, ()))
            elif (include_scalar_captures
                  and type(value) in (str, bytes, bool, int, float, type(None))
                  and name not in written_captures):
                value = _freeze_binding(value)
            elif (isinstance(value, BaseException)
                  or ((not include_dispatch_values or name in written_captures)
                      and not isinstance(frozen, _BindingReference)
                      and not _executable_binding_entries(frozen))):
                # Scalar/container state can advance between calls. An opaque
                # object is an execution backend until proven otherwise, so
                # retain its identity even if the object is not callable.
                # A rebuilt method's read-only captures can instead be
                # destinations and retain their selected values.
                value = _NONEXECUTABLE_CAPTURE
            elif include_dispatch_values:
                # Rebuilt wrappers can share one mutable options container.
                # Its dispatch values are selected inputs, even when the
                # rebuilt tool reads the same container object later.
                value = (_dispatch_list_binding(value) if type(value) is list
                         else _freeze_binding(value))
        captures.append(value)
    return (method.__code__, tuple(captures),
            _freeze_binding(method.__defaults__),
            _freeze_binding(method.__kwdefaults__))


def _wrapper_bindings(tool, *, include_execution_state=True, include_dispatch_values=False):
    """Capture bound class and instance values of a recreated plain wrapper."""
    # Tool authors may explicitly identify exact dicts used as advancing
    # execution state (for example, per-argument pagination cursors). Their
    # container identity and executable members remain selected bindings;
    # ordinary scalar route fields never qualify for this exemption.
    mutable_state_fields = getattr(type(tool), "registration_mutable_state_fields", ())
    if (type(mutable_state_fields) not in (tuple, frozenset)
            or any(type(name) is not str for name in mutable_state_fields)):
        raise TypeError("registration_mutable_state_fields must be exact string names")
    mutable_state_fields = frozenset(mutable_state_fields)
    instance_fields = getattr(tool, "__dict__", {})
    if any(type(instance_fields.get(name)) is not dict for name in mutable_state_fields):
        raise TypeError("registration mutable state fields must be instance dictionaries")

    # A rebuilt wrapper can allocate its own lock without changing the
    # delegate that runs under that lock.
    def freeze(value, *, dispatch=False):
        if type(value) is asyncio.Lock:
            return asyncio.Lock
        return _freeze_binding(value, retain_containers=not dispatch, wrapper=tool)

    execution_fields = set()
    written_fields = set()
    list_field_uses = {}
    subscript_fields = {}
    inspected_methods = set()
    pending_methods = []
    for name in ("execute", "func"):
        bound = getattr(tool, name, None)
        pending_methods.extend((
            (getattr(type(tool), name, None), True),
            (getattr(bound, "__func__", bound), getattr(bound, "__self__", None) is tool),
        ))
    while pending_methods:
        method, on_tool = pending_methods.pop()
        if not isinstance(method, FunctionType) or method in inspected_methods:
            continue
        inspected_methods.add(method)
        receiver = (method.__code__.co_varnames[0]
                    if method.__code__.co_argcount else None)
        receiver_captures = set()
        for capture_name, cell in zip(
            method.__code__.co_freevars, method.__closure__ or (),
        ):
            try:
                if cell.cell_contents is tool:
                    receiver_captures.add(capture_name)
            except ValueError:
                continue
        on_tool = on_tool or bool(receiver_captures)
        for source, (appended, safe) in _append_only_list_uses(
            method, receiver=receiver,
            receiver_captures=receiver_captures,
        ).items():
            if source[0] != "field":
                continue
            prior_appended, prior_safe = list_field_uses.get(
                source[1], (False, True)
            )
            list_field_uses[source[1]] = (
                prior_appended or appended, prior_safe and safe,
            )
        subscript_sources, _, read_attrs, written_attrs = _subscript_mutation_sources(
            method, receiver=receiver,
            receiver_captures=receiver_captures,
        )
        for field, keys in subscript_sources.items():
            subscript_fields.setdefault(field, set()).update(keys)
        execution_fields.update(read_attrs)
        written_fields.update(written_attrs)
        pending_methods.append((getattr(method, "__wrapped__", None), on_tool))
        if on_tool:
            for field in read_attrs:
                member = next(
                    (vars(cls)[field] for cls in type(tool).__mro__
                     if field in vars(cls)), None,
                )
                if isinstance(member, property):
                    pending_methods.append((member.fget, True))
                elif isinstance(member, (staticmethod, classmethod)):
                    pending_methods.append((member.__func__, True))
                elif isinstance(member, FunctionType):
                    pending_methods.append((member, True))
                else:
                    bound_helper = getattr(tool, "__dict__", {}).get(field)
                    while isinstance(bound_helper, partial):
                        bound_helper = bound_helper.func
                    if (isinstance(bound_helper, MethodType)
                            and bound_helper.__self__ is tool):
                        pending_methods.append((bound_helper.__func__, True))
    execution_fields.difference_update(written_fields)

    def opaque_backend(name, binding):
        # Only opaque values read by the selected execution method are
        # dispatch dependencies. Result state and completed timestamps are
        # not part of the registration merely because they are opaque.
        return name in execution_fields and isinstance(binding, _BindingReference)

    def dispatch_value(name, value):
        # Every read-only field used by execution is a selected dispatch
        # input, including scalar destinations on a retained concrete handle.
        # Direct writes were removed from execution_fields above.
        return (name in execution_fields
                and name not in mutable_state_fields
                and not (type(value) is list
                         and list_field_uses.get(name) == (True, True)))

    def binding_for(name, value):
        if name in mutable_state_fields:
            return _mutable_state_map_binding(value, wrapper=tool)
        if dispatch_value(name, value) and isinstance(value, Mapping):
            return _dispatch_map_binding(value, subscript_fields.get(name, ()))
        if dispatch_value(name, value) and type(value) is list:
            return _dispatch_list_binding(value)
        return freeze(value, dispatch=dispatch_value(name, value))

    callables = {"execute", "func"}
    bindings = {}
    for name, value in getattr(tool, "__dict__", {}).items():
        if name in callables:
            continue
        binding = binding_for(name, value)
        if (include_execution_state or name in mutable_state_fields or callable(value)
                or dispatch_value(name, value)
                or opaque_backend(name, binding)
                or _executable_binding_entries(binding)):
            bindings[name] = binding

    def method_binding(method, cls, name):
        if isinstance(method, FunctionType) and method.__qualname__ == f"{cls.__qualname__}.{name}":
            return freeze(_wrapper_method_fields(
                method, (cls,), include_execution_state=include_execution_state,
                include_dispatch_values=include_dispatch_values,
                wrapper=tool,
            ))
        return binding_for(name, method)

    for depth, cls in enumerate(type(tool).__mro__):
        bindings[depth] = (cls.__module__, cls.__qualname__)
        for name, member in vars(cls).items():
            if (name.startswith("__") or name == "_abc_impl"
                    or (name in callables and (depth == 0 or isinstance(member, MemberDescriptorType)))):
                continue
            if isinstance(member, MemberDescriptorType):
                try:
                    value = member.__get__(tool, type(tool))
                except AttributeError:
                    continue
                binding = binding_for(name, value)
                if (include_execution_state or callable(value)
                        or dispatch_value(name, value)
                        or opaque_backend(name, binding)
                        or _executable_binding_entries(binding)):
                    bindings[depth, name] = binding
            elif isinstance(member, (staticmethod, classmethod)):
                bindings[depth, name] = type(member), method_binding(member.__func__, cls, name)
            elif isinstance(member, property):
                bindings[depth, name] = property, tuple(method_binding(method, cls, name)
                    for method in (member.fget, member.fset, member.fdel))
            else:
                binding = method_binding(member, cls, name)
                if (include_execution_state or callable(member)
                        or dispatch_value(name, member)
                        or opaque_backend(name, binding)
                        or _executable_binding_entries(binding)):
                    bindings[depth, name] = binding
    return bindings


def _tool_argument_contract(tool, *, schema_definition=None):
    from kestrel_sovereign.agent.direct_tool_arguments import tool_argument_contract

    if schema_definition is None:
        project = getattr(getattr(tool, "schema", None), "to_openai_format", None)
        if callable(project):
            schema_definition = project()
    return _freeze_binding((schema_definition, tool_argument_contract(tool)))


def _tool_execution_contract(tool, *, concrete, schema_definition=None):
    return (_tool_implementation(tool, concrete=concrete),
            _tool_argument_contract(tool, schema_definition=schema_definition))


def _mounted_tool_definition(definition, name):
    # A plugin may return the same cached definition on every read.
    definition = deepcopy(definition)
    definition['function']['name'] = name
    return definition


def _feature_catalog_snapshots(feature):
    """Read the inventory twice to distinguish concrete handles from rebuilt wrappers."""
    def read():
        inventory = {}
        for tool in feature.get_tools() or ():
            inventory.setdefault(tool.name, tool)
        return inventory

    return read(), read()


def _capture_feature_catalog_tool(host, feature, tool, catalog_snapshots, catalog_resolver,
                                  confirm_catalog_selection):
    """Bind a catalog selection to its implementation and any mount of that tool."""
    name = tool.name

    def catalog_entry():
        if catalog_resolver is not None:
            return catalog_resolver()
        return next((candidate for candidate in (feature.get_tools() or ())
                     if candidate.name == name), None)

    if catalog_resolver is not None:
        published, second = catalog_entry(), catalog_entry()
    else:
        first, repeated = (catalog_snapshots if catalog_snapshots is not None
                           else _feature_catalog_snapshots(feature))
        published, second = first.get(name), repeated.get(name)
    # Concrete catalogs publish the same handle on each read. Some Feature
    # implementations construct wrappers on demand, so compare their methods
    # while retaining the exact object for concrete catalogs.
    concrete = published is tool or (published is not None and second is published)
    execution_contract = _tool_execution_contract(tool, concrete=concrete)
    wrapper_bindings = None if concrete else _wrapper_bindings(
        tool, include_execution_state=False, include_dispatch_values=True,
    )
    retained_bindings = _wrapper_bindings(tool, include_execution_state=False)

    def matches(candidate):
        if (candidate is None or candidate.name != name or (concrete and candidate is not tool)
                or _tool_execution_contract(candidate, concrete=concrete) != execution_contract):
            return False
        if candidate is tool:
            # Keep checking retained delegates and schema after the tool
            # starts using its own state, such as a pagination cursor.
            return _wrapper_bindings(candidate, include_execution_state=False) == retained_bindings
        if concrete:
            return False
        return _wrapper_bindings(
            candidate, include_execution_state=False, include_dispatch_values=True,
        ) == wrapper_bindings

    if confirm_catalog_selection and not matches(published):
        return None

    def mounts():
        matching = []
        for direct_name, mounted in getattr(host, "_direct_tools", {}).items():
            if getattr(mounted, "name", None) != name:
                continue
            owner = host._tool_to_feature.get(direct_name)
            registration = host._explored_features.get(owner)
            if (getattr(mounted, "feature", None) is feature
                    or getattr(registration, "feature", None) is feature):
                matching.append((direct_name, registration))
        return matching

    original_mounts = mounts()

    def require_current():
        if (published is None or not matches(tool) or not matches(catalog_entry())
                or mounts() != original_mounts):
            raise ResourceConflict("Feature catalog tool registration changed before execution")

    return require_current


@dataclass(repr=False)
class _ToolExecution:
    """Caller-local execution facts, independent of a tool's business result."""

    started: bool = False
    returned: bool = False
    admitted: bool = False
    audit_recorded: bool = False
    audit_attempted: bool = False
    audit_error: BaseException | None = None
    arguments: dict | None = None
    native_action: NativeActionContext | None = None
    action_declaration: NativeAction | None = None
    registration: object | None = None
    tool: Any = None
    tool_name: str | None = None
    owner: str | None = None
    owner_lease: object | None = None

    def capture_registration(self, agent, tool_name, tool, binding=None):
        """Snapshot the engine's own selection, before any awaited approval."""
        self.tool, self.tool_name = tool, tool_name
        if binding is not None:
            self.owner, self.registration = binding.owner, binding.registration
        else:
            self.owner = agent._tool_to_feature.get(tool_name)
            self.registration = agent._explored_features.get(self.owner)

    def release_owner_lease(self, agent):
        if self.owner_lease is not None:
            agent._release_task_owner_hold(self.owner_lease)
            self.owner_lease = None


@dataclass(eq=False, repr=False)
class _OwnerRegistration:
    owner: str
    registration_id: str
    feature: Any | None = None
    feature_activation: object | None = None
    follows_feature_catalog: bool = False
    task_holds: set = field(default_factory=set)


@dataclass(eq=False, repr=False)
class _TaskOwnerHold:
    agent: Any
    registration: _OwnerRegistration
    handle: str | None = None
    released: bool = False


async def _record_incomplete_tool_dispatch(host, execution, *, tool_name, adapter,
        args, session_id, dispatch_start, dispatch_id, error, parent_dispatch_id=None):
    """Record one original incomplete execution without producing a tool result."""
    if execution.audit_recorded:
        return
    unknown = execution.started
    await host._log_tool_dispatch(
        tool_name=tool_name, adapter=adapter,
        args=execution.arguments if execution.arguments is not None else args,
        result={"success": False, "error": "Tool invocation did not complete"},
        session_id=session_id, dispatch_start=dispatch_start,
        status_hint="error",
        error_class=("ResourceOutcomeUnknown" if unknown else
            type(error).__name__ if error is not None else "CancelledError"),
        error_message=(TOOL_OUTCOME_UNCONFIRMED if unknown else
            "Invocation stopped before tool execution"),
        dispatch_id=dispatch_id, parent_dispatch_id=parent_dispatch_id,
        required=True, execution_witness=execution,
    )
    execution.audit_recorded = True


@dataclass(frozen=True)
class _GovernedToolBinding:
    """An in-process reference to one owner's mounted registration batch.

    The existing owner registry carries the batch identity. No second tool
    registry or serialized bearer credential is involved.
    """

    agent: Any
    name: str
    owner: str
    registration: object
    tool: Any
    security_feature: str
    validate_feature_registration: Callable[[], None] | None = None
    native_actions: tuple[NativeAction, ...] = ()
    registration_id: str = ''

    @property
    def is_current(self) -> bool:
        current = (
            self.agent._explored_features.get(self.owner) is self.registration
            and self.agent._direct_tools.get(self.name) is self.tool
            and self.agent._tool_to_feature.get(self.name) == self.owner
        )

        if not current:
            return False
        if self.validate_feature_registration is not None:
            try:
                self.validate_feature_registration()
            except ResourceConflict:
                return False
        return True

    def require_current(self) -> None:
        if not self.is_current:
            raise ResourceConflict("Tool registration expired; reopen the originating view")

    async def invoke(self, arguments: Dict[str, Any], *, session_id: str, operation_id: str,
                     source: str = "external") -> Any:
        return await self._invoke(arguments, session_id=session_id,
                                  operation_id=operation_id, source=source)

    async def invoke_action(self, name: str, arguments: Dict[str, Any], *,
            native_action: NativeActionContext, session_id: str, operation_id: str,
            source: str = 'mcp-task') -> Any:
        self.require_current()
        context = snapshot_action_context(native_action)
        declaration = next((action for action in self.native_actions if action.name == name), None)
        if (declaration is None or context.action != name or context.method != declaration.method
                or context.owner != self.owner or context.tool_name != self.name
                or context.registration_id != self.registration_id):
            raise ResourceConflict('Native action does not match the original tool registration')
        if source != 'mcp-task':
            raise ValueError('Native Task actions require their own invocation namespace')
        return await self._invoke(arguments, session_id=session_id, operation_id=operation_id,
                                  source=source, context=context, declaration=declaration)

    async def _invoke(self, arguments, *, session_id, operation_id, source,
                      context=None, declaration=None):
        from kestrel_sovereign.agent.invocation import validate_invocation_id
        from kestrel_sovereign.tools.effect_invocation import ToolEffectOperation
        from kestrel_sovereign.llm.adapter import ToolCall
        from kestrel_sovereign.storage.db.interface import DatabaseError

        self.require_current()
        if not isinstance(arguments, dict):
            raise TypeError("Tool arguments must be a dictionary")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("A tool invocation requires a session_id")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("A tool invocation requires a source")
        namespaces = {'external': 'mcp_app', 'mcp-app': 'mcp_app', 'mcp-input': 'mcp_input'}
        if context is not None:
            namespaces['mcp-task'] = 'mcp_task'
        if source not in namespaces:
            raise ValueError('Unsupported governed tool invocation source')
        operation_id = validate_invocation_id(operation_id)
        call = ToolCall(id=str(uuid4()), name=self.name, arguments=deepcopy(arguments))
        execution = _ToolExecution(native_action=context, action_declaration=declaration)
        dispatch_start = time.time()
        from kestrel_sovereign._async_ownership import OwnedTaskOutcome, raise_owned_outcome
        from kestrel_sovereign.execution_custody import is_execution_control_error

        async def finalize(outcome):
            if execution.audit_recorded or not execution.admitted:
                return
            await _record_incomplete_tool_dispatch(self.agent, execution,
                tool_name=self.name, adapter=f"{self.owner}.{self.name}",
                args=call.arguments, session_id=session_id,
                dispatch_start=dispatch_start, dispatch_id=call.id, error=outcome.error)

        outcome = await self.agent._execute_tool_operation_at_stop_boundary(
            lambda: self.agent._dispatch_tool_call(
                call,
                features_by_tool_name={}, known_tools=self.agent._known_tool_names(),
                messages=[], iteration=0, user_message=None, session_id=session_id,
                bound_tool=self, bound_execution=execution, source=source,
            ),
            name="bound-tool-invocation", cancel_on_caller_cancellation=True,
            finalize=finalize,
            tool_operation=ToolEffectOperation(namespaces[source], operation_id, self.owner,
                self.name, deepcopy(call.arguments), session_id, native_action=context),
        )
        error = outcome.error
        if isinstance(error, Exception) and not is_execution_control_error(error) and (
            isinstance(error, DatabaseError)
            or (execution.started and not isinstance(
                error, (ResourceConflict, ResourceOutcomeUnknown, asyncio.CancelledError),
            ))
        ):
            message = (
                "Tool audit could not be confirmed; reconcile before retrying"
                if isinstance(error, DatabaseError)
                else TOOL_OUTCOME_UNCONFIRMED
            )
            unknown = ResourceOutcomeUnknown(message)
            unknown.__cause__ = error
            outcome = OwnedTaskOutcome(outcome.result, unknown, outcome.cancellation)
        return raise_owned_outcome(outcome, operation="governed bound tool invocation", retain_originals=True)


@dataclass(frozen=True)
class _RegistryNames:
    """Every name the live registry resolves, split by where it comes from."""

    #: Dispatcher names and ``@tool`` names of enabled, loaded features. These
    #: stay resolvable whether or not they are mounted as direct tools.
    feature_backed: frozenset
    #: Names currently mounted in ``_direct_tools``, including those (MCP
    #: tools, collision-renamed tools) that no feature's ``get_tools()`` carries.
    mounted: frozenset
    #: Features whose ``get_tools()`` raised, so their ``@tool`` names are absent.
    unreadable_features: tuple
    features_loaded: int
    features_enabled: int


def _derive_registry_names(agent: Any) -> _RegistryNames:
    """Derive the registry's names from what is actually loaded (#2929).

    A module function rather than a method so the orchestrator's test doubles,
    which bind a fixed list of real methods onto a ``MagicMock``, reach it
    through the methods they do bind.
    """
    mounted = frozenset(
        name for name in (getattr(agent, "_direct_tools", None) or {})
        if isinstance(name, str)
    )
    backed = {
        name for name in agent._registered_features_by_tool_name()
        if isinstance(name, str)
    }
    unreadable = []
    features = list((getattr(agent, "features", None) or {}).items())
    enabled = 0
    for key, feature in features:
        if not bool(getattr(feature, "enabled", True)):
            continue
        enabled += 1
        get_tools = getattr(feature, "get_tools", None)
        if not callable(get_tools):
            continue
        try:
            for tool in get_tools() or []:
                name = getattr(tool, "name", None)
                if isinstance(name, str) and name:
                    backed.add(name)
        except Exception:  # noqa: BLE001 — one broken feature mustn't
            # shrink the allowlist for every other feature; it is named in the
            # refusal evidence instead, since its own names DO drop out (#2935).
            unreadable.append(str(key))
    return _RegistryNames(
        feature_backed=frozenset(backed),
        mounted=mounted,
        unreadable_features=tuple(sorted(unreadable)),
        features_loaded=len(features),
        features_enabled=enabled,
    )


def _resolvable_tool_names(agent: Any) -> KnownToolNames:
    """Every name the live registry resolves, stamped with its provenance."""
    generation = registry_generation(agent)
    names = _derive_registry_names(agent)
    return KnownToolNames(
        names.feature_backed | names.mounted,
        registry_generation=generation,
        features_loaded=names.features_loaded,
        features_enabled=names.features_enabled,
        unreadable_features=names.unreadable_features,
    )


class ToolRegistryMixin:
    """Mixin providing dynamic tool loading and management for KestrelAgent."""

    # Startup-promoted operational features, including artifact and configured
    # visual tools, need enough
    # headroom for the common model_agent + memory_feature exploration
    # path without immediately evicting the first explored
    # feature. Leave room for the five Google Workspace MCP catalogs (63
    # tools) alongside the standard startup set (60 tools).
    MAX_DIRECT_TOOLS = 128
    MAX_MODEL_TOOLS = 128

    # OpenAI (and most providers) cap function names at 64 chars matching
    # ``^[a-zA-Z0-9_-]+$``. A single over-length name rejects the entire tool
    # list request, so every dynamically-generated name is bounded here.
    MAX_TOOL_NAME_LEN = 64

    def _bounded_unique_tool_name(
        self, candidate: str, reserved: Collection[str] = (),
    ) -> str:
        """Return a provider-safe (<=64 char), registry-unique tool name.

        Provider function names must match ``^[a-zA-Z0-9_-]+$``; MCP tool names
        routinely contain ``.``/``/``/``:`` (e.g. ``server.tool``,
        ``fetch/raw``), so any invalid char is replaced first — otherwise a
        single bad name rejects the whole tool-list request. The schema name is
        purely the LLM-facing handle; the tool's own ``.execute`` knows the real
        downstream name, so renaming here is safe.

        Over-length candidates (common for MCP owners that are package names
        or URLs once prefixed) are then truncated and suffixed with a short
        stable hash of the full candidate. Any residual collision (including
        ones created by sanitisation, e.g. ``fetch.raw`` and ``fetch/raw``) gets
        a numeric suffix. Uniqueness is checked against ``_direct_tools`` and
        ``reserved`` (the names a batch not yet committed has claimed) so two
        owners, or two tools of one batch, can never end up writing the same
        schema name.
        """
        candidate = re.sub(r"[^a-zA-Z0-9_-]", "_", str(candidate))
        occupied = self._direct_tools
        limit = self.MAX_TOOL_NAME_LEN
        if len(candidate) > limit:
            digest = hashlib.sha1(candidate.encode()).hexdigest()[:8]
            candidate = f"{candidate[: limit - 9]}_{digest}"
        if candidate not in occupied and candidate not in reserved:
            return candidate
        base = candidate[: limit - 4]
        suffix = 2
        name = f"{base}_{suffix}"
        while name in occupied or name in reserved:
            suffix += 1
            name = f"{base}_{suffix}"
        return name

    def _new_mounted_tool_name(self, name: str, owner: str, reserved: Collection[str]) -> str:
        if name in self._direct_tools or name in reserved:
            safe_owner = re.sub(r"\W+", "_", str(owner))
            name = f"{safe_owner}__{name}"
        return self._bounded_unique_tool_name(name, reserved)

    def _build_feature_tools(self, *, explored_dispatchers: set[str] | None = None) -> List[Dict[str, Any]]:
        """
        Build the list of feature tools for the orchestrator LLM.

        Each feature is exposed as a high-level tool that the orchestrator
        can call. The feature then handles the task using its own tools
        and context (A2A pattern).

        Returns:
            List of tools in OpenAI function calling format
        """
        tools = []
        failed_features = []

        for feature in self.features.values():
            try:
                if not self._feature_visible_to_llm(feature):
                    continue
                # Skip subagent dispatcher for pre-explored features
                # (their individual tools are already in the direct tool list)
                if (feature.tool_name in self._explored_features
                        and feature.tool_name not in (explored_dispatchers or ())):
                    continue
                tool_def = feature.to_orchestrator_tool()
                tools.append(tool_def)
                logging.info(f"[AGENTIC] Added tool: {feature.tool_name}")
            except (AttributeError, TypeError, KeyError, ValueError) as e:
                logging.error(f"[AGENTIC] FAILED to build tool for {feature.name}: {e}")
                failed_features.append({"name": feature.name, "error": str(e)})
            except Exception as e:
                logging.error(f"[AGENTIC] FAILED to build tool for {feature.name}: {e}", exc_info=True)
                failed_features.append({"name": feature.name, "error": str(e)})

        # Log summary
        logging.info(f"[AGENTIC] Built {len(tools)} tools from {len(self.features)} features")
        if failed_features:
            logging.error(f"[AGENTIC] Failed features: {failed_features}")

        return tools

    def _build_all_tools(self) -> list:
        """Build combined tool list: feature dispatchers + explored individual tools."""
        return self.build_progressive_tool_schemas()

    def build_progressive_tool_schemas(
        self,
        *,
        include_direct_tools: bool = True,
        max_direct_tools: int | None = None,
    ) -> List[Dict[str, Any]]:
        """Return the current progressive-disclosure tool view.

        Non-chat transports such as voice realtime use the same registry
        state as the chat orchestrator: feature dispatcher tools are visible
        first, and direct ``@tool`` schemas appear only after the feature has
        been explored through subagent dispatch.  ``max_direct_tools`` caps the
        direct-tool portion of this view for sessions that need a smaller
        transport-level tool budget. The combined view also has a separate
        model request budget, without evicting registered tools.
        """
        tools = self._build_feature_tools()[:self.MAX_MODEL_TOOLS]
        hidden_tools = self._hidden_context_tools()
        hidden_features = self._hidden_context_features()
        direct_tools = [
            tool_def
            for tool_def in self._direct_tool_defs
            if not self._direct_tool_hidden_from_context(
                tool_def,
                hidden_tools=hidden_tools,
                hidden_features=hidden_features,
            )
        ]
        direct_limit = len(direct_tools) if include_direct_tools else 0
        if max_direct_tools is not None and max_direct_tools >= 0:
            direct_limit = min(direct_limit, max_direct_tools)
        if direct_limit == len(direct_tools) and len(tools) + direct_limit <= self.MAX_MODEL_TOOLS:
            return tools + direct_tools

        names = [tool['function']['name'] for tool in direct_tools]
        owners = {name: self._tool_to_feature.get(name, '') for name in names}
        explored = set(owners.values()) & self._explored_features.keys()
        if explored:
            # Reserve dispatchers for features whose direct tools might be
            # omitted. Registry ownership and context hiding are unchanged.
            tools = self._build_feature_tools(explored_dispatchers=explored)[:self.MAX_MODEL_TOOLS]
        if not direct_limit:
            return tools

        in_use = names_held_by_live_turn(self)
        pinned = self._pinned_features
        priority = sorted(range(len(names)), key=lambda index: (
            names[index] in in_use, owners[names[index]] in pinned, index,
        ), reverse=True)
        dispatchers = {tool['function']['name'] for tool in tools}
        uncovered = Counter(owners.values())
        remaining = self.MAX_MODEL_TOOLS - len(tools)
        selected = set()
        for index in priority:
            if len(selected) == direct_limit:
                break
            owner = owners[names[index]]
            replaces_dispatcher = owner in explored and owner in dispatchers and uncovered[owner] == 1
            if not remaining and not replaces_dispatcher:
                continue
            uncovered[owner] -= 1
            selected.add(index)
            if replaces_dispatcher:
                dispatchers.remove(owner)
            else:
                remaining -= 1

        tools = [tool for tool in tools if tool['function']['name'] in dispatchers]
        return tools + [tool for index, tool in enumerate(direct_tools) if index in selected]

    def _visible_features_by_tool_name(self) -> Dict[str, Any]:
        """Return feature dispatch targets currently visible to the LLM."""
        return {
            feature.tool_name: feature
            for feature in self.features.values()
            if self._feature_visible_to_llm(feature)
        }

    def _visible_known_tool_names(self) -> set[str]:
        """Return the tool names currently *advertised* to the LLM.

        This is the schema view — what ``_build_all_tools`` puts in the request
        — and it is deliberately narrower than what the agent can dispatch:
        progressive disclosure hides tools, exploration replaces a feature's
        dispatcher with its individual tools, and LRU eviction sheds direct
        tools. Use :meth:`_known_tool_names` for the guardrail allowlist;
        anything narrower rejects live capability as "unknown" (#2929).
        """
        return {
            tool_def["function"]["name"]
            for tool_def in self._build_all_tools()
            if isinstance(tool_def.get("function", {}).get("name"), str)
        }

    def _registered_features_by_tool_name(self) -> Dict[str, Any]:
        """Return every dispatchable loaded feature keyed by dispatcher name.

        Same enabled/dispatch-capability gates as
        :meth:`_visible_features_by_tool_name`, minus the context-profile
        filter: hiding a feature is a prompt-budget decision, not a capability
        boundary, so a hidden feature is still *known* and still dispatchable
        if the model names it. A soft-disabled feature (``enabled=False``) is
        excluded — that one IS a capability boundary (#2522).
        """
        return {
            feature.tool_name: feature
            for feature in self.features.values()
            if bool(getattr(feature, "enabled", True))
            and self._feature_supports_subagent_dispatch(feature)
        }

    def _registered_tool_names(self) -> KnownToolNames:
        """Return every tool name the live registry can resolve.

        Derived from what is actually loaded, never hand-maintained (#2929):

        * subagent dispatcher names of every enabled, dispatchable feature —
          whether or not that feature has been explored (exploration drops the
          dispatcher from the *schema* view, which is what made a name that
          worked one call ago bounce on the next),
        * every ``@tool`` name those features expose, promoted or not,
        * every direct tool currently mounted, including dynamically-mounted
          ones (MCP servers etc.) that belong to no feature.

        This is the set ``execute_named_tool`` resolves against, so it is what
        that path records as its allowlist (#2935).
        """
        return _resolvable_tool_names(self)

    def _known_tool_names(self) -> KnownToolNames:
        """Return the guardrail allowlist for this turn.

        The union of what the LLM is currently shown
        (:meth:`_visible_known_tool_names`) and what the live registry can
        resolve (:meth:`_registered_tool_names`). Membership is *derived*, so
        it cannot drift from the features that are loaded, and it cannot shrink
        mid-turn as exploration, eviction, or a context profile changes the
        advertised view — both of which produced pre-permission, unaudited
        bounces of legitimately registered tools (#2929).

        The result carries the registry generation and feature counts it was
        derived from, so a refusal can say what produced the set (#2935).
        """
        return _resolvable_tool_names(self).widened(
            self._visible_known_tool_names()
        )

    def _feature_for_tool_owner(self, owner):
        """Resolve the published Feature matching the tool's permission owner."""
        if owner is None:
            return None
        features = getattr(self, "features", {})
        for feature in features.values():
            if getattr(feature, "tool_name", None) == owner:
                return feature
        return features.get(owner)

    def register_dynamic_tools(
        self, owner: str, tools, *, pin: bool = False,
        on_registered: Callable[[Any, GovernedToolBinding], None] | None = None,
        feature: Any | None = None,
        follow_feature_catalog: bool = False,
    ) -> int:
        """Mount runtime tools owned by ``owner`` into the direct-tool registry.

        This is the single primitive for adding first-class, LLM-callable tools
        at runtime. Both feature exploration (``owner`` = ``feature.tool_name``)
        and out-of-band tool sources such as MCP servers (``owner`` =
        ``"mcp:<server>"``) go through here, so every dynamically-mounted tool
        gets the same progressive-disclosure schema slot, LRU eviction, and —
        because execution flows through ``_dispatch_direct_tool`` —
        ``ToolResult`` envelope, ``a2a_tool_dispatches`` row, hook, and
        permission treatment.

        ``tools`` is any iterable of tool handles exposing ``.name`` and
        ``.schema.to_openai_format()`` plus an awaitable ``.execute(**kwargs)``
        (the SDK ``AgentTool`` protocol). Names that collide with an existing
        direct tool are disambiguated as ``<owner>__<tool.name>`` (the owner is
        sanitised to a schema-safe token first). Returns how many of ``tools``
        are still mounted once LRU eviction has run: fewer than offered, and
        possibly none, when the cap is reached and every older owner is pinned
        or held by the live turn, so the mount itself is what gets evicted
        (#2935). That eviction is logged at WARNING.

        ``owner`` is recorded in ``_explored_features`` so eviction and
        :meth:`unregister_dynamic_tools` treat feature- and non-feature owners
        uniformly. ``pin=True`` exempts the owner from LRU eviction.
        A host promotion passes its ``feature`` so the batch retains its
        owner even before activation publishes the feature in the host map.
        An owner key with live tools stays with its original feature activation.
        Only a full-catalog promotion adds new tools when the feature refreshes.

        ``schema.model_visible=False`` keeps a tool mounted and governed but
        omits it from model schemas. Exposure is not authorization. A synchronous
        ``on_registered(tool, binding)`` callback receives only tools retained
        after eviction, with their actual disambiguated names. Bindings expire
        when this owner is registered again, unmounted, or evicted, or when
        the tool's execution or argument contract changes in place. Callbacks
        must not mutate the registry.

        A batch is mounted whole or not at all (#3923). If iterating ``tools``,
        reading a tool's ``name`` or ``schema``, or converting its schema
        raises, the exception propagates and the registry is exactly as it was:
        no handle, definition, ownership, owner epoch (so the owner's retained
        bindings stay valid), pin or generation changes. Eviction and the
        callbacks run after the batch has committed, so an exception from
        ``on_registered`` propagates with the batch still mounted: the later
        callbacks are not called, and :meth:`unregister_dynamic_tools` retires
        the whole batch.
        Permissions: a tool not present in the security permission store
        resolves to ``PermissionLevel.ASK`` (the safe default — never a silent
        ALLOW), so dynamically-mounted tools are always gated. Letting an
        operator *preconfigure* ALLOW/DENY for non-feature owners (the security
        feature only enumerates ``self.agent.features`` today) is handled in
        #1979 PR5; it is a convenience, not a safety gap.
        """
        if on_registered is not None and not callable(on_registered):
            raise TypeError("on_registered must be callable")
        # Prepare the whole batch without touching the registry: iterating
        # ``tools``, a tool's ``name``/``schema`` and its schema conversion are
        # plugin code, and any of it can raise.
        prepared = []
        claimed: set[str] = set()
        for tool in list(tools):
            name = self._new_mounted_tool_name(tool.name, owner, claimed)
            schema = tool.schema
            definition = schema.to_openai_format()
            tool_def = _mounted_tool_definition(definition, name)
            visible = getattr(schema, "model_visible", True) is not False
            claimed.add(name)
            actions = capture_native_actions(tool)
            contract = (_tool_execution_contract(tool, concrete=True, schema_definition=definition)
                        if on_registered is not None else None)
            bindings = (_wrapper_bindings(tool, include_execution_state=False)
                        if on_registered is not None else None)
            prepared.append((name, tool, tool_def, visible, actions, contract, bindings))
        previous = self._explored_features.get(owner)
        if feature is None:
            feature = _activating_mount_feature(self)
        if feature is None:
            feature = (previous.feature if isinstance(previous, _OwnerRegistration)
                       else self._feature_for_tool_owner(owner))
        activation = getattr(feature, "_kestrel_activation_token", None)
        if (isinstance(previous, _OwnerRegistration)
                and (previous.feature is not feature or previous.feature_activation is not activation)
                and owner in self._tool_to_feature.values()):
            raise ResourceConflict("Tool mount owner already belongs to a different feature activation")
        # Commit after validating the whole batch and its lifecycle owner.
        registration_id = uuid4().hex
        follows_catalog = (
            follow_feature_catalog
            or (isinstance(previous, _OwnerRegistration)
                and previous.feature is feature
                and previous.feature_activation is activation
                and previous.follows_feature_catalog)
        )
        registration = _OwnerRegistration(owner, registration_id, feature=feature, feature_activation=activation,
                                          follows_feature_catalog=follows_catalog)
        self._explored_features[owner] = registration
        if pin:
            self._pinned_features.add(owner)
        for name, tool, tool_def, visible, _, _, _ in prepared:
            self._direct_tools[name] = tool
            if visible:
                self._direct_tool_defs.append(tool_def)
            self._tool_to_feature[name] = owner
        bump_registry_generation(self)
        self._maybe_evict_direct_tools()
        retained = [(name, tool, actions, contract, bindings)
                    for name, tool, _, _, actions, contract, bindings in prepared
                    if self._direct_tools.get(name) is tool]
        registered = len(retained)
        logging.info(
            f"[DYNAMIC-TOOLS] Registered {registered} of {len(prepared)} direct "
            f"tools for '{owner}'. Total: {len(self._direct_tools)}"
        )
        if on_registered is not None:
            for name, tool, actions, contract, bindings in retained:
                permission_key = self._security_feature_name_for_tool(name, publishing_feature=feature)
                on_registered(tool, _GovernedToolBinding(
                    self, name, owner, registration, tool,
                    permission_key,
                    validate_feature_registration=_capture_tool_feature_registration(
                        self, tool, tool_name=name,
                        for_binding=True, permission_key=permission_key,
                        mounted_contract=contract, mounted_bindings=bindings),
                    native_actions=actions, registration_id=registration_id,
                ))
        return registered

    def unregister_dynamic_tools(self, owner: str) -> int:
        """Remove all direct tools owned by ``owner`` (inverse of
        :meth:`register_dynamic_tools`).

        Used when a feature is disabled or an MCP server is removed. Returns the
        number of tools removed.
        """
        to_remove = [
            name for name, tool_owner in self._tool_to_feature.items()
            if tool_owner == owner
        ]
        for name in to_remove:
            self._direct_tools.pop(name, None)
            self._tool_to_feature.pop(name, None)
        if to_remove:
            removed = set(to_remove)
            self._direct_tool_defs = [
                tool_def for tool_def in self._direct_tool_defs
                if tool_def.get("function", {}).get("name") not in removed
            ]
        was_mounted = self._explored_features.pop(owner, None) is not None
        self._pinned_features.discard(owner)
        if to_remove or was_mounted:
            bump_registry_generation(self)
        return len(to_remove)

    def _feature_tool_mounts(self, feature):
        """Identify the exact owner batches and mounted names of a feature."""
        owners = {owner for owner, batch in self._explored_features.items()
                  if isinstance(batch, _OwnerRegistration) and batch.feature is feature}
        names = {name for name, owner in self._tool_to_feature.items() if owner in owners}
        return owners, names

    def _clear_retired_tool_context_hides(self, names) -> None:
        """Release context hides when their exact mounted names are retired."""
        hidden = getattr(self, "_tool_context_hidden_tools", None)
        if isinstance(hidden, set):
            hidden.difference_update(names)

    def _unregister_feature_tool_mounts(self, feature, canonical_owner):
        """Retire exact lifecycle mounts and return their formerly mounted names."""
        owners, removed = self._feature_tool_mounts(feature)
        if canonical_owner not in self._explored_features:
            self._pinned_features.discard(canonical_owner)
        for owner in owners:
            self.unregister_dynamic_tools(owner)
        return removed

    def _register_explored_feature_tools(self, feature) -> None:
        """Register a feature's individual tools for direct calling.

        After a successful subagent dispatch, the feature's @tool methods
        become available for the orchestrator to call directly without
        a subagent LLM hop. Thin wrapper over :meth:`register_dynamic_tools`
        that adds the feature-specific idempotency guard and ToolResult
        contract enforcement.
        """
        if feature.tool_name in self._explored_features:
            return
        # Enforce the ToolResult return contract for migrated features
        # (#1042 layer 4 / #1061). No-op for non-migrated modules; raises
        # ToolResultContractError for migrated modules whose @tool
        # methods don't annotate ``-> ToolResult``. Catching the
        # registration failure rather than letting it propagate would
        # silently ship an honesty-violating tool, so we let it surface.
        enforce_tool_result_contract(feature)
        self.register_dynamic_tools(feature.tool_name, feature.get_tools(), feature=feature,
                                    follow_feature_catalog=True)

    def _promote_feature_tools(self, feature) -> None:
        self._register_explored_feature_tools(feature)
        batch = self._explored_features.get(feature.tool_name)
        if isinstance(batch, _OwnerRegistration) and batch.feature is feature:
            self._pinned_features.add(feature.tool_name)

    def _refresh_promoted_feature_tools(self, feature, tools) -> None:
        """Reconcile the feature's mounted catalog and its existing aliases."""
        from kestrel_sovereign.features.isolated_runtime import IsolatedFeatureTool

        owner = feature.tool_name
        batch = self._explored_features.get(owner)
        canonical = (isinstance(batch, _OwnerRegistration) and batch.feature is feature
                     and batch.follows_feature_catalog)
        replacements = {tool.name: tool for tool in tools}
        canonical_names = set()
        updates = {}

        def stage(name, tool_owner, tool):
            schema = tool.schema if tool is not None else None
            definition = (_mounted_tool_definition(schema.to_openai_format(), name)
                          if schema is not None and schema.model_visible else None)
            updates[name] = (tool_owner, tool, definition)

        for name, old in self._direct_tools.items():
            if not isinstance(old, IsolatedFeatureTool) or old._feature is not feature:
                continue
            tool_owner = self._tool_to_feature[name]
            if canonical and tool_owner == owner:
                canonical_names.add(old.name)
            new = replacements.get(old.name)
            if new is not old:
                stage(name, tool_owner, new)

        if canonical:
            for name, tool in replacements.items():
                if name not in canonical_names:
                    stage(self._new_mounted_tool_name(name, owner, updates), owner, tool)

        if not updates:
            return
        # Only these individual registrations changed. The retained owner
        # batch continues to identify bindings for every surviving handle.
        changed = {}
        emptied = set()
        removed_names = set()
        for name, (tool_owner, tool, definition) in updates.items():
            if tool is not None:
                self._direct_tools[name] = tool
                self._tool_to_feature[name] = tool_owner
            else:
                del self._direct_tools[name]
                emptied.add(self._tool_to_feature.pop(name))
                removed_names.add(name)
            changed[name] = definition
        definitions = []
        for existing in self._direct_tool_defs:
            definition = changed.pop(existing['function']['name'], existing)
            if definition is not None:
                definitions.append(definition)
        definitions.extend(definition for definition in changed.values() if definition is not None)
        self._direct_tool_defs = definitions
        self._clear_retired_tool_context_hides(removed_names)
        for alias_owner in emptied - set(self._tool_to_feature.values()):
            if not canonical or alias_owner != owner:
                self.unregister_dynamic_tools(alias_owner)
        bump_registry_generation(self)
        self._maybe_evict_direct_tools()

    def _acquire_task_owner_hold(self, binding, *, max_holds: int,
                                 max_held_tools: int) -> _TaskOwnerHold:
        """Bound LRU retention on the actual registration; never grant work."""
        if (type(binding) is not _GovernedToolBinding or binding.agent is not self
                or type(binding.registration) is not _OwnerRegistration):
            raise ResourceConflict('Task retention requires the original registered tool')
        binding.require_current()
        if (type(max_holds) is not int or max_holds <= 0
                or type(max_held_tools) is not int or not 0 < max_held_tools < self.MAX_DIRECT_TOOLS):
            raise ValueError('Task owner budgets require positive limits and direct-tool headroom')
        registrations = [registration for registration in self._explored_features.values()
            if type(registration) is _OwnerRegistration]
        if sum(len(registration.task_holds) for registration in registrations) >= max_holds:
            raise ResourceConflict('Task owner hold capacity is exhausted')
        pinned = self._pinned_features
        held_owners = {registration.owner for registration in registrations
            if registration.task_holds and registration.owner not in pinned}
        if binding.owner not in pinned:
            held_owners.add(binding.owner)
        tool_owners = self._tool_to_feature.values()
        retained_tools = sum(owner in held_owners for owner in tool_owners)
        pinned_tools = sum(owner in pinned for owner in tool_owners)
        # The Task budget excludes pinned tools, but both consume registry slots.
        if (retained_tools > max_held_tools or (binding.owner not in pinned
                and retained_tools + pinned_tools >= self.MAX_DIRECT_TOOLS)):
            raise ResourceConflict('Task owner tools would exhaust registry headroom')
        hold = _TaskOwnerHold(self, binding.registration)
        binding.registration.task_holds.add(hold)
        return hold

    def _release_task_owner_hold(self, hold: _TaskOwnerHold) -> None:
        """Release once, including after explicit retirement of the old epoch."""
        if type(hold) is not _TaskOwnerHold or hold.agent is not self:
            raise TypeError('Task owner hold belongs to another registry')
        if not hold.released:
            hold.registration.task_holds.discard(hold)
            hold.released = True

    def _maybe_evict_direct_tools(self) -> None:
        """Evict least-recently-explored feature's tools if over limit.

        Skips features in ``_pinned_features`` (#1580 / D). The pin
        tier protects startup-promoted operationally-critical features
        (Peers / Tasks / Spawn / Save / StrategicMemory) so a long
        session can't silently drop tools the agent depends on for
        basic orchestration. Logged eviction lists the actual tool
        names (not just a count) so the operator can spot a
        regression in the audit trail.

        Also skips, while the agent's turn is live, an owner holding a tool
        that turn has already been allowed to call that no feature's
        ``get_tools()`` carries (#2935). Evicting a feature's tools leaves them
        resolvable through the feature; evicting an MCP tool or a
        collision-renamed one unmounts the only copy, and exploration runs
        mid-turn, so the next call to a tool that just answered was refused as
        not in the allowlist.

        Active Task custody can independently retain the original registration.
        Both the hold count and the tools of held unpinned owners are bounded
        before admission; explicit unmount still invalidates that epoch.

        When every older owner is pinned or held, the owner whose registration
        overflowed the cap is the oldest evictable one, so it goes: an explored
        feature stays reachable through its dispatcher, while an MCP mount is
        refused and ``register_dynamic_tools`` reports none mounted. That
        eviction, and any other that passed over a held owner, is a WARNING
        naming the evicted tools and the held owners.
        When nothing at all is evictable, nothing is unmounted: the count stays
        over the cap, with a WARNING, until the first registration after the
        turn.
        """
        pinned = getattr(self, "_pinned_features", set())
        in_use = names_held_by_live_turn(self)
        feature_backed = None

        def _held_by_live_turn(owner) -> bool:
            nonlocal feature_backed
            at_risk = [
                name for name, tool_owner in self._tool_to_feature.items()
                if tool_owner == owner and name in in_use
            ]
            if not at_risk:
                return False
            if feature_backed is None:
                feature_backed = _derive_registry_names(self).feature_backed
            return any(name not in feature_backed for name in at_risk)

        while len(self._direct_tools) > self.MAX_DIRECT_TOOLS:
            # Find oldest UNPINNED feature the live turn is not holding.
            held, turn_held, task_held = [], [], []
            oldest = None
            for owner in self._explored_features:
                if owner in pinned:
                    continue
                if _held_by_live_turn(owner):
                    held.append(owner)
                    turn_held.append(owner)
                    continue
                registration = self._explored_features[owner]
                if type(registration) is _OwnerRegistration and registration.task_holds:
                    held.append(owner)
                    task_held.append(owner)
                    continue
                oldest = owner
                break
            if oldest is None:
                # Every remaining feature is pinned or held by the live
                # turn — eviction is impossible. Log and bail so we don't
                # loop forever. A held owner is evictable again by the
                # first registration after its turn ends; a pinned one never.
                logging.warning(
                    "[DYNAMIC-TOOLS] Cannot evict: all %d explored owners "
                    "are pinned or held by active work (pinned: %s; "
                    "held by this turn: %s; held by Tasks: %s). Direct-tool count %d exceeds "
                    "cap %d.",
                    len(self._explored_features),
                    sorted(pinned),
                    sorted(turn_held),
                    sorted(task_held),
                    len(self._direct_tools),
                    self.MAX_DIRECT_TOOLS,
                )
                return
            del self._explored_features[oldest]
            to_remove = [k for k, v in self._tool_to_feature.items() if v == oldest]
            for name in to_remove:
                del self._direct_tools[name]
                del self._tool_to_feature[name]
            self._direct_tool_defs = [
                d for d in self._direct_tool_defs
                if d["function"]["name"] not in to_remove
            ]
            bump_registry_generation(self)
            # Log the actual evicted names, not just a count (#1580 /
            # D). Without names, regressions are impossible to spot
            # in retro audit.
            preview = sorted(to_remove)[:10]
            tail = (
                f" (+{len(to_remove) - 10} more)"
                if len(to_remove) > 10 else ""
            )
            if held:
                # LRU would have taken a held owner. What went instead may be
                # the owner being registered right now: say so out loud.
                logging.warning(
                    "[DYNAMIC-TOOLS] Evicted %d tool(s) from %s in place of "
                    "held owner(s) (turn: %s; Tasks: %s): %s%s",
                    len(to_remove), oldest, ", ".join(turn_held), ", ".join(task_held),
                    ", ".join(preview), tail,
                )
            else:
                logging.info(
                    "[DYNAMIC-TOOLS] Evicted %d tool(s) from %s: %s%s",
                    len(to_remove), oldest, ", ".join(preview), tail,
                )

    def _build_features_prompt_section(self) -> str:
        """
        Build a dynamic system prompt section describing loaded features.

        This informs the LLM about what features/subagents are available,
        their capabilities, and the commands they provide.

        Returns:
            Formatted string describing loaded features
        """
        if not self.features:
            return ""

        feature_sections = []

        hidden_tools = self._hidden_context_tools()
        for feature in self.features.values():
            try:
                if not self._feature_visible_to_llm(feature):
                    continue
                # Feature name and description
                feature_sections.append(f"\n### {feature.name}")
                feature_sections.append(f"**Capabilities:** {feature.tool_description}")

                # List the feature's tools/commands
                tools = feature.get_tools()
                if tools:
                    feature_sections.append("\n**Available commands:**")
                    for tool in tools:
                        if tool.name in hidden_tools:
                            continue
                        cmd_prefix = tool.schema.command_prefix or ""
                        if cmd_prefix:
                            feature_sections.append(f"- `{cmd_prefix}` - {tool.schema.description}")
                        else:
                            feature_sections.append(f"- {tool.name}: {tool.schema.description}")
            except (AttributeError, TypeError, KeyError) as e:
                logging.warning(f"Failed to build prompt section for feature {feature.name}: {e}")
            except Exception as e:
                logging.warning(f"Failed to build prompt section for feature {feature.name}: {e}", exc_info=True)

        if not feature_sections:
            return ""

        sections = ["\n\n## LOADED FEATURES (Active Subagents)\n"]
        sections.append("These are your ACTIVE subagents. They are loaded and ready to use RIGHT NOW:\n")
        sections.extend(feature_sections)
        sections.append("\n\n**CRITICAL:** When asked about your subagents, capabilities, or available tools, LIST the features above by name. They ARE your active subagents. Never say 'no active subagents' - that is incorrect.")
        return "\n".join(sections)

    def _feature_supports_subagent_dispatch(self, feature: Any) -> bool:
        return (
            getattr(feature, "supports_subagent_dispatch", True) is True
            and callable(getattr(feature, "to_orchestrator_tool", None))
            and callable(getattr(feature, "execute_as_subagent", None))
        )

    def _feature_visible_to_llm(self, feature: Any) -> bool:
        """Whether a loaded feature is currently exposed to the orchestrator LLM.

        Three gates, all required:

        * **enabled** — a feature soft-disabled through the ``/disable`` endpoint
          stays LOADED in ``self.features`` (so ``/enable`` can restore the same
          instance) with ``enabled=False``, but it must NOT appear as a callable
          dispatcher tool, in the features prompt, or in the visible-subagent map
          while disabled (kestrel-sovereign#2522 P1). ``getattr(..., True)``
          keeps features that never set the flag (the normal booted state)
          visible.
        * **not hidden by the active tool-context profile** — progressive
          disclosure can hide a feature for the current turn.
        * **supports subagent dispatch** — the feature has not opted out of
          model-facing execution and exposes both ``to_orchestrator_tool`` and
          ``execute_as_subagent``. HTTP-only services can remain enabled without
          advertising an executable capability they do not implement.

        One source of truth shared by :meth:`_build_feature_tools`,
        :meth:`_visible_features_by_tool_name`, and
        :meth:`_build_features_prompt_section`, so the disabled/hidden gate can
        never drift between the tool list, the subagent map, and the prompt.
        """
        return (
            bool(getattr(feature, "enabled", True))
            and self._feature_supports_subagent_dispatch(feature)
            and not self._feature_hidden_from_context(feature)
        )

    def _hidden_context_features(self) -> set[str]:
        hidden = getattr(self, "_tool_context_hidden_features", set())
        return {str(item) for item in hidden}

    def _hidden_context_tools(self) -> set[str]:
        hidden = getattr(self, "_tool_context_hidden_tools", set())
        return {str(item) for item in hidden}

    def _feature_hidden_from_context(self, feature: Any) -> bool:
        hidden = self._hidden_context_features()
        return feature.tool_name in hidden or feature.name in hidden

    def _direct_tool_hidden_from_context(
        self,
        tool_def: Dict[str, Any],
        *,
        hidden_tools: set[str],
        hidden_features: set[str],
    ) -> bool:
        name = tool_def.get("function", {}).get("name")
        if not isinstance(name, str):
            return False
        if name in hidden_tools:
            return True
        feature_name = self._tool_to_feature.get(name)
        return feature_name in hidden_features
