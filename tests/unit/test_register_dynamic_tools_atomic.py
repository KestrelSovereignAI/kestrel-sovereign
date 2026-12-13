"""``register_dynamic_tools`` mounts a batch whole or not at all (#3923).

Before #3923 the owner's epoch and each tool's handle were written before the
tool's schema was converted, so a batch that raised part-way left a callable
handle no owner could retire, and expired the owner's retained bindings even
though the replacement never mounted.
"""

import asyncio
from collections import UserDict
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from kestrel_sdk.resources import ResourceConflict
from kestrel_sdk.tools.base import ToolCategory, ToolParameter, ToolSchema

from kestrel_sovereign.agent.tool_allowlist import registry_generation
from kestrel_sovereign.agent.tool_registry import _capture_tool_feature_registration
from kestrel_sovereign.kestrel_agent import KestrelAgent


class _Tool:
    def __init__(self, name):
        self.name = name
        self.schema = ToolSchema(
            name, f"{name} tool", ToolCategory.UTILITY,
            parameters=[ToolParameter("query", "string", "Query")],
        )

    async def execute(self, **args):
        return {"success": True, "result": args}


def test_concrete_mounted_closure_delegate_change_revokes_selection():
    """The retained handle must not call a new closure delegate after approval."""
    def first():
        return "first"

    def replacement():
        return "replacement"

    delegate = first

    class ConcreteTool(_Tool):
        async def execute(self, **args):
            return delegate()

    tool = ConcreteTool("probe")
    host = SimpleNamespace(
        _direct_tools={"probe": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    delegate = replacement
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_in_place_keyword_default_change_revokes_selected_tool():
    """Approval cannot cover a different omitted keyword default."""
    class DefaultTool(_Tool):
        async def execute(self, *, label="first"):
            return label

    tool = DefaultTool("sample")
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    DefaultTool.execute.__kwdefaults__["label"] = "second"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_literal_map_write_does_not_exempt_dispatch_destination():
    """Writing a fixed key does not prove its value is only cursor state."""
    class RoutedTool(_Tool):
        def __init__(self):
            super().__init__("sample")
            self.options = {"destination": "approved"}

        async def execute(self):
            destination = self.options["destination"]
            self.options["destination"] = destination
            return destination

    tool = RoutedTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.options["destination"] = "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_scalar_write_does_not_exempt_dispatch_destination():
    """Reassigning a selected scalar does not make it cursor state."""
    class RoutedTool(_Tool):
        def __init__(self):
            super().__init__("sample")
            self.destination = "approved"

        async def execute(self):
            destination = self.destination
            self.destination = destination
            return destination

    tool = RoutedTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.destination = "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_concrete_tool_pins_captured_list_destinations():
    """An in-place captured route change expires its concrete selection."""
    destinations = ["approved"]

    class RoutedTool(_Tool):
        async def execute(self):
            return destinations[0]

    tool = RoutedTool("sample")
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    destinations[0] = "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_rebuilt_catalog_shared_dispatch_change_revokes_selection():
    """A shared options dictionary is a selected dispatch input."""
    def wrapper(options):
        class SharedOptionsTool(_Tool):
            async def execute(self):
                return options["label"]
        return SharedOptionsTool("sample")

    options = {"label": "first"}
    host = SimpleNamespace(features={})
    feature = SimpleNamespace(
        agent=host, enabled=True, get_tools=lambda: [wrapper(options)],
    )
    host.features["sample"] = feature
    selected = feature.get_tools()[0]
    validate = _capture_tool_feature_registration(
        host, selected, feature, from_catalog=True,
    )
    validate()
    options["label"] = "second"
    with pytest.raises(ResourceConflict, match="Feature catalog tool registration changed"):
        validate()


def test_rebuilt_instance_dispatch_change_revokes_selection():
    """An instance-held options map is also a selected dispatch input."""
    def wrapper(options):
        class OptionsTool(_Tool):
            def __init__(self):
                super().__init__("sample")
                self.options = options

            async def execute(self):
                return self.options["label"]
        return OptionsTool()

    options = {"label": "first"}
    host = SimpleNamespace(features={})
    feature = SimpleNamespace(
        agent=host, enabled=True, get_tools=lambda: [wrapper(options)],
    )
    host.features["sample"] = feature
    selected = feature.get_tools()[0]
    validate = _capture_tool_feature_registration(
        host, selected, feature, from_catalog=True,
    )
    validate()
    options["label"] = "second"
    with pytest.raises(ResourceConflict, match="Feature catalog tool registration changed"):
        validate()


def test_rebuilt_opaque_backend_keeps_original_identity():
    """Recreating a wrapper around the same backend must preserve admission."""
    backend = object()

    def wrapper():
        class BackendTool(_Tool):
            async def execute(self):
                return backend
        return BackendTool("sample")

    host = SimpleNamespace(features={})
    feature = SimpleNamespace(agent=host, enabled=True, get_tools=lambda: [wrapper()])
    host.features["sample"] = feature
    validate = _capture_tool_feature_registration(
        host, feature.get_tools()[0], feature, from_catalog=True,
    )
    validate()


@pytest.mark.parametrize("map_type", [dict, UserDict])
def test_concrete_instance_dispatch_change_revokes_selection(map_type):
    """A retained handle cannot use a new destination after approval."""
    class OptionsTool(_Tool):
        def __init__(self):
            super().__init__("sample")
            self.options = map_type({"destination": "approved"})

        async def execute(self):
            return self.options["destination"]

    tool = OptionsTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.options["destination"] = "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


@pytest.mark.parametrize("tuple_keys", [False, True])
def test_dispatch_map_reorder_revokes_selected_route(tuple_keys):
    """Iteration order is a selected input when it picks a backend."""
    first = ("first",) if tuple_keys else "first"
    second = ("second",) if tuple_keys else "second"

    class OrderedTool(_Tool):
        def __init__(self):
            super().__init__("sample")
            self.backends = {first: object(), second: object()}

        async def execute(self):
            return next(iter(self.backends.values()))

    tool = OrderedTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    old = tool.backends.pop(first)
    tool.backends[first] = old
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_concrete_closure_dispatch_change_revokes_selection():
    """A retained handle must also pin a read-only closure map."""
    options = {"destination": "approved"}

    class OptionsTool(_Tool):
        async def execute(self):
            return options["destination"]

    tool = OptionsTool("sample")
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    options["destination"] = "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_concrete_scalar_dispatch_change_revokes_selection():
    """A retained handle pins a read-only scalar routing field."""
    class RouteTool(_Tool):
        def __init__(self):
            super().__init__("sample")
            self.destination = "approved"

        async def execute(self):
            return self.destination

    tool = RouteTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.destination = "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_concrete_read_only_scalar_closure_change_revokes_selection():
    """A concrete method's captured destination stays selected through approval."""
    destination = "approved"

    class RouteTool(_Tool):
        async def execute(self):
            return destination

    tool = RouteTool("sample")
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    destination = "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_concrete_fused_local_load_pins_route():
    """Python 3.14 may load a call argument and self in one opcode."""
    def send(value, destination):
        return value, destination

    class RouteTool(_Tool):
        def __init__(self):
            super().__init__("sample")
            self.destination = "approved"

        async def execute(self, value):
            return send(value, self.destination)

    tool = RouteTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.destination = "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_concrete_augmented_cursor_advances_without_exempting_route():
    """A declared scalar cursor advances while a separate route stays pinned."""
    class PagedTool(_Tool):
        registration_mutable_state_fields = ("cursor",)

        def __init__(self):
            super().__init__("sample")
            self.cursor = 0
            self.destination = "approved"

        async def execute(self):
            self.cursor += 1
            return self.cursor, self.destination

    tool = PagedTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.cursor = 1
    validate()
    tool.destination = "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_concrete_helper_backend_change_revokes_selection():
    """An unchanged helper cannot mask a replaced client used by execution."""
    class HelperTool(_Tool):
        def __init__(self):
            super().__init__("sample")
            self.client = object()

        def deliver(self):
            return self.client

        async def execute(self):
            return self.deliver()

    tool = HelperTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.client = object()
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_concrete_nested_helper_backend_change_revokes_selection():
    """Fields read by transitively called helpers are part of admission."""
    class HelperTool(_Tool):
        def __init__(self):
            super().__init__("sample")
            self.client = object()

        def backend(self):
            return self.client

        def deliver(self):
            return self.backend()

        async def execute(self):
            return self.deliver()

    tool = HelperTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.client = object()
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_concrete_helper_cursor_can_advance():
    """A helper can advance a declared scalar cursor."""
    class HelperTool(_Tool):
        registration_mutable_state_fields = ("cursor",)

        def __init__(self):
            super().__init__("sample")
            self.cursor = 0

        def advance(self):
            self.cursor += 1
            return self.cursor

        async def execute(self):
            return self.advance()

    tool = HelperTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.cursor = 1
    validate()


@pytest.mark.asyncio
@pytest.mark.parametrize("from_catalog", [False, True])
async def test_declared_per_key_cursor_state_survives_two_calls(from_catalog):
    """An owned cursor map can advance without changing its selected tool."""
    class PagedTool(_Tool):
        registration_mutable_state_fields = ("cursors",)

        def __init__(self):
            super().__init__("sample")
            self.cursors = {}

        async def execute(self, *, collection):
            page = self.cursors.get(collection, 0) + 1
            self.cursors[collection] = page
            return page

    tool = PagedTool()
    if from_catalog:
        host = SimpleNamespace(features={})
        feature = SimpleNamespace(agent=host, enabled=True, get_tools=lambda: [tool])
        host.features["sample"] = feature
        validate = _capture_tool_feature_registration(
            host, tool, feature, from_catalog=True,
        )
    else:
        host = SimpleNamespace(
            _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
        )
        validate = _capture_tool_feature_registration(host, tool)
    validate()
    assert await tool.execute(collection="inbox") == 1
    validate()
    assert await tool.execute(collection="inbox") == 2
    validate()


@pytest.mark.asyncio
@pytest.mark.parametrize("from_catalog", [False, True])
async def test_declared_scalar_cursor_can_change_from_none_to_token(from_catalog):
    """A declared cursor token can begin absent and acquire a string value."""
    class PagedTool(_Tool):
        registration_mutable_state_fields = ("cursor",)

        def __init__(self):
            super().__init__("sample")
            self.cursor = None

        async def execute(self):
            self.cursor = "next-page"
            return self.cursor

    tool = PagedTool()
    if from_catalog:
        host = SimpleNamespace(features={})
        feature = SimpleNamespace(agent=host, enabled=True, get_tools=lambda: [tool])
        host.features["sample"] = feature
        validate = _capture_tool_feature_registration(
            host, tool, feature, from_catalog=True,
        )
    else:
        host = SimpleNamespace(
            _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
        )
        validate = _capture_tool_feature_registration(host, tool)
    validate()
    assert await tool.execute() == "next-page"
    validate()


@pytest.mark.asyncio
async def test_declared_cursor_state_allows_rebuilt_catalog_wrappers():
    """Fresh equivalent wrappers need not share the selected cursor dict."""
    class PagedTool(_Tool):
        registration_mutable_state_fields = ("cursors",)

        def __init__(self):
            super().__init__("sample")
            self.cursors = {}

        async def execute(self, *, collection):
            page = self.cursors.get(collection, 0) + 1
            self.cursors[collection] = page
            return page

    host = SimpleNamespace(features={})
    feature = SimpleNamespace(
        agent=host, enabled=True, get_tools=lambda: [PagedTool()],
    )
    host.features["sample"] = feature
    selected = feature.get_tools()[0]
    validate = _capture_tool_feature_registration(
        host, selected, feature, from_catalog=True,
    )
    validate()
    assert await selected.execute(collection="inbox") == 1
    validate()
    selected.cursors = {}
    with pytest.raises(ResourceConflict, match="Feature catalog tool registration changed"):
        validate()


@pytest.mark.asyncio
async def test_declared_update_cursor_keeps_direct_registration_current():
    """A declared cursor map can use update without expiring its binding."""
    class PagedTool(_Tool):
        registration_mutable_state_fields = ("cursors",)

        def __init__(self):
            super().__init__("sample")
            self.cursors = {}
            self.destination = "approved"

        async def execute(self, *, collection):
            page = self.cursors.get(collection, 0) + 1
            self.cursors.update({collection: page})
            return page, self.destination

    tool = PagedTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    assert await tool.execute(collection="inbox") == (1, "approved")
    validate()
    assert await tool.execute(collection="inbox") == (2, "approved")
    validate()
    tool.destination = "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


@pytest.mark.asyncio
async def test_undeclared_update_map_cannot_be_assumed_cursor_only():
    """A computed update key may also select a dispatch value."""
    class MixedTool(_Tool):
        def __init__(self):
            super().__init__("sample")
            self.state = {"destination": 1}

        async def execute(self, *, collection):
            destination = self.state["destination"]
            page = self.state.get(collection, 0) + 1
            self.state.update({collection: page})
            return destination, page

    tool = MixedTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    assert await tool.execute(collection="inbox") == (1, 1)
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


@pytest.mark.parametrize("tuple_key", [False, True])
def test_declared_cursor_state_still_pins_callable_delegates(tuple_key):
    """A mutable state declaration cannot replace an executable delegate."""
    key = ("next",) if tuple_key else "next"

    class RoutedTool(_Tool):
        registration_mutable_state_fields = ("cursors",)

        def __init__(self):
            super().__init__("sample")
            self.cursors = {key: lambda: "first"}

        async def execute(self):
            return self.cursors[key]()

    tool = RoutedTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.cursors[key] = lambda: "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_mutable_state_declaration_cannot_exempt_scalar_backend():
    class RoutedTool(_Tool):
        registration_mutable_state_fields = ("client",)

        def __init__(self):
            super().__init__("sample")
            self.client = object()

        async def execute(self):
            return self.client

    tool = RoutedTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    with pytest.raises(TypeError, match="instance dictionaries"):
        _capture_tool_feature_registration(host, tool)


def test_mutable_state_declaration_rejects_opaque_backend_in_map():
    class RoutedTool(_Tool):
        registration_mutable_state_fields = ("cursors",)

        def __init__(self):
            super().__init__("sample")
            self.cursors = {("next",): object()}

        async def execute(self):
            return self.cursors[("next",)]

    tool = RoutedTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    with pytest.raises(TypeError, match="scalar cursors or callable delegates"):
        _capture_tool_feature_registration(host, tool)


def test_instance_assigned_execute_pins_its_wrapper_dispatch_map():
    """A closure over its own tool must retain the fields that execution reads."""
    tool = _Tool("sample")
    tool.options = {"destination": "approved"}

    async def execute():
        return tool.options["destination"]

    tool.execute = execute
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.options["destination"] = "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


def test_undeclared_rebuilt_shared_cursor_change_is_refused():
    """A closure map needs an explicit owned field before it can change."""
    def wrapper(state):
        class CursorTool(_Tool):
            async def execute(self):
                state["cursor"] += 1
                return state["cursor"]
        return CursorTool("sample")

    state = {"cursor": 0}
    host = SimpleNamespace(features={})
    feature = SimpleNamespace(
        agent=host, enabled=True, get_tools=lambda: [wrapper(state)],
    )
    host.features["sample"] = feature
    selected = feature.get_tools()[0]
    validate = _capture_tool_feature_registration(
        host, selected, feature, from_catalog=True,
    )
    validate()
    state["cursor"] = 1
    with pytest.raises(ResourceConflict, match="Feature catalog tool registration changed"):
        validate()


def test_instance_cursor_assignment_can_advance():
    """A declared map permits a Python 3.14 fused cursor write."""
    class PagedTool(_Tool):
        registration_mutable_state_fields = ("state",)

        def __init__(self):
            super().__init__("sample")
            self.state = {"cursor": 0}

        async def execute(self):
            cursor = self.state["cursor"]
            next_cursor = cursor + 1
            self.state["cursor"] = next_cursor
            return cursor

    tool = PagedTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.state["cursor"] = 1
    validate()


def test_instance_cursor_assignment_from_helper_can_advance():
    """A declared cursor map can receive a helper result."""
    def next_cursor():
        return 1

    class PagedTool(_Tool):
        registration_mutable_state_fields = ("state",)

        def __init__(self):
            super().__init__("sample")
            self.state = {"cursor": 0}

        async def execute(self):
            self.state["cursor"] = next_cursor()
            return self.state["cursor"]

    tool = PagedTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.state["cursor"] = 1
    validate()


def test_recreated_wrapper_can_advance_append_only_capture():
    """A closure's append-only result history is execution state."""
    def wrapper(history):
        class HistoryTool(_Tool):
            async def execute(self):
                history.append("used")
                return len(history)
        return HistoryTool("sample")

    history = []
    host = SimpleNamespace(features={})
    feature = SimpleNamespace(
        agent=host, enabled=True, get_tools=lambda: [wrapper(history)],
    )
    host.features["sample"] = feature
    validate = _capture_tool_feature_registration(
        host, feature.get_tools()[0], feature, from_catalog=True,
    )
    validate()
    history.append("used")
    validate()


def test_recreated_wrapper_pins_read_only_list_route():
    """A list captured only for dispatch remains a selected input."""
    def wrapper(routes):
        class RouteTool(_Tool):
            async def execute(self):
                return routes[0]
        return RouteTool("sample")

    routes = ["approved"]
    host = SimpleNamespace(features={})
    feature = SimpleNamespace(
        agent=host, enabled=True, get_tools=lambda: [wrapper(routes)],
    )
    host.features["sample"] = feature
    validate = _capture_tool_feature_registration(
        host, feature.get_tools()[0], feature, from_catalog=True,
    )
    validate()
    routes[0] = "different"
    with pytest.raises(ResourceConflict, match="Feature catalog tool registration changed"):
        validate()


@pytest.mark.asyncio
async def test_recreated_wrapper_accepts_new_task_bookkeeping():
    """An in-flight worker is state even when the handler awaits it by index."""
    children = []

    def wrapper():
        class WorkerTool(_Tool):
            async def execute(self):
                return await children[0]
        return WorkerTool("sample")

    host = SimpleNamespace(features={})
    feature = SimpleNamespace(
        agent=host, enabled=True, get_tools=lambda: [wrapper()],
    )
    host.features["sample"] = feature
    validate = _capture_tool_feature_registration(
        host, feature.get_tools()[0], feature, from_catalog=True,
    )
    validate()
    child = asyncio.get_running_loop().create_future()
    children.append(child)
    try:
        validate()
    finally:
        child.cancel()


def test_recreated_wrapper_rejects_new_list_destination():
    """An initially empty route list cannot acquire a new destination."""
    routes = []

    def wrapper():
        class RouteTool(_Tool):
            async def execute(self):
                return routes[0]
        return RouteTool("sample")

    host = SimpleNamespace(features={})
    feature = SimpleNamespace(
        agent=host, enabled=True, get_tools=lambda: [wrapper()],
    )
    host.features["sample"] = feature
    validate = _capture_tool_feature_registration(
        host, feature.get_tools()[0], feature, from_catalog=True,
    )
    validate()
    routes.append("new destination")
    with pytest.raises(ResourceConflict, match="Feature catalog tool registration changed"):
        validate()


def test_concrete_tool_can_advance_append_only_history():
    """A retained handle does not revoke itself by appending a result."""
    class HistoryTool(_Tool):
        def __init__(self):
            super().__init__("sample")
            self.history = []

        async def execute(self):
            self.history.append("used")
            return len(self.history)

    tool = HistoryTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.history.append("used")
    validate()


def test_concrete_tool_pins_list_route_even_if_it_appends():
    """Reading an indexed destination keeps an otherwise mutable list pinned."""
    class RouteTool(_Tool):
        def __init__(self):
            super().__init__("sample")
            self.routes = ["approved"]

        async def execute(self):
            self.routes.append("used")
            return self.routes[0]

    tool = RouteTool()
    host = SimpleNamespace(
        _direct_tools={"sample": tool}, _tool_to_feature={}, _explored_features={},
    )
    validate = _capture_tool_feature_registration(host, tool)
    validate()
    tool.routes[0] = "different"
    with pytest.raises(ResourceConflict, match="Original direct tool registration changed"):
        validate()


@pytest.mark.parametrize("storage", ["closure", "instance"])
def test_mutable_cursor_does_not_exempt_shared_dispatch_value(storage):
    """A writable cursor cannot let a later destination change pass admission."""
    def wrapper(cursors, routing):
        class MixedStateTool(_Tool):
            registration_mutable_state_fields = ("cursors",)

            def __init__(self):
                super().__init__("sample")
                self.cursors = cursors
                if storage == "instance":
                    self.destination = routing["destination"]

            async def execute(self):
                self.cursors["cursor"] += 1
                if storage == "instance":
                    return self.destination
                return routing["destination"]

        return MixedStateTool()

    cursors = {"cursor": 0}
    routing = {"destination": "approved"}
    host = SimpleNamespace(features={})
    feature = SimpleNamespace(
        agent=host, enabled=True, get_tools=lambda: [wrapper(cursors, routing)],
    )
    host.features["sample"] = feature
    selected = feature.get_tools()[0]
    validate = _capture_tool_feature_registration(
        host, selected, feature, from_catalog=True,
    )
    validate()
    cursors["cursor"] = 1
    validate()
    routing["destination"] = "different"
    with pytest.raises(ResourceConflict, match="Feature catalog tool registration changed"):
        validate()


def test_computed_state_write_does_not_exempt_read_destination():
    """A computed write target must not make an unrelated read-only key mutable."""
    key = "cursor"

    def wrapper(state):
        class MixedStateTool(_Tool):
            async def execute(self):
                state[key] = state["destination"]
                return state["destination"]
        return MixedStateTool("sample")

    state = {"cursor": "initial", "destination": "approved"}
    host = SimpleNamespace(features={})
    feature = SimpleNamespace(
        agent=host, enabled=True, get_tools=lambda: [wrapper(state)],
    )
    host.features["sample"] = feature
    validate = _capture_tool_feature_registration(
        host, feature.get_tools()[0], feature, from_catalog=True,
    )
    validate()
    state["destination"] = "different"
    with pytest.raises(ResourceConflict, match="Feature catalog tool registration changed"):
        validate()


def test_unrelated_subscript_write_does_not_exempt_dispatch_read():
    """The literal read key is not the target of a write to a call argument."""
    def wrapper(state):
        class OtherTargetTool(_Tool):
            async def execute(self, output):
                output["cursor"] = state["destination"]
                return state["destination"]
        return OtherTargetTool("sample")

    state = {"destination": "approved"}
    host = SimpleNamespace(features={})
    feature = SimpleNamespace(
        agent=host, enabled=True, get_tools=lambda: [wrapper(state)],
    )
    host.features["sample"] = feature
    validate = _capture_tool_feature_registration(
        host, feature.get_tools()[0], feature, from_catalog=True,
    )
    validate()
    state["destination"] = "different"
    with pytest.raises(ResourceConflict, match="Feature catalog tool registration changed"):
        validate()


class _CachingSchema(ToolSchema):
    """A schema that hands back the one dict it caches, as a plugin may."""

    def to_openai_format(self):
        cached = self.__dict__.get("_cached_definition")
        if cached is None:
            cached = self.__dict__["_cached_definition"] = super().to_openai_format()
        return cached


class _CachingTool(_Tool):
    def __init__(self, name):
        super().__init__(name)
        self.schema = _CachingSchema(name, f"{name} tool", ToolCategory.UTILITY)


class _SecondReadFailsSchema(ToolSchema):
    def to_openai_format(self):
        reads = self.__dict__.get("_reads", 0) + 1
        self.__dict__["_reads"] = reads
        if reads == 2:
            raise RuntimeError("schema changed during binding capture")
        return super().to_openai_format()


class _MalformedSchema:
    model_visible = True

    def to_openai_format(self):
        raise AttributeError("malformed schema")


class _MalformedSchemaTool(_Tool):
    def __init__(self, name="bad"):
        super().__init__(name)
        self.schema = _MalformedSchema()


class _UnreadableSchemaTool:
    """A plugin whose ``schema`` getter itself raises."""

    def __init__(self, name):
        self.name = name

    @property
    def schema(self):
        raise RuntimeError("schema unavailable")


@pytest.fixture
def agent():
    with patch("kestrel_sovereign.kestrel_agent.LLMService"):
        a = KestrelAgent(did="did:test:agent")
    a.features = {}
    return a


def _snapshot(agent):
    """Everything a registration can change, in order and by identity."""
    return {
        "handles": list(agent._direct_tools.items()),
        "definitions": deepcopy(agent._direct_tool_defs),
        "ownership": list(agent._tool_to_feature.items()),
        "epochs": list(agent._explored_features.items()),
        "pins": set(agent._pinned_features),
        "generation": registry_generation(agent),
    }


def _assert_no_orphans(agent):
    """Every handle has a mounted owner, and exactly the visible ones a schema."""
    assert set(agent._direct_tools) == set(agent._tool_to_feature)
    assert set(agent._tool_to_feature.values()) <= set(agent._explored_features)
    advertised = [d["function"]["name"] for d in agent._direct_tool_defs]
    assert len(advertised) == len(set(advertised))
    visible = {
        name for name, tool in agent._direct_tools.items()
        if getattr(tool.schema, "model_visible", True) is not False
    }
    assert set(advertised) == visible


def _mount(agent, owner, tools, **kwargs):
    bindings = []
    count = agent.register_dynamic_tools(
        owner, tools, on_registered=lambda _, binding: bindings.append(binding), **kwargs,
    )
    assert count == len(bindings)
    return bindings


@pytest.mark.asyncio
async def test_mounted_declared_scalar_cursor_stays_current_after_token_change(agent):
    """The mounted admission binding accepts an advancing declared token."""
    class PagedTool(_Tool):
        registration_mutable_state_fields = ("cursor",)

        def __init__(self):
            super().__init__("sample")
            self.cursor = None

        async def execute(self):
            self.cursor = "next-page"
            return self.cursor

    tool = PagedTool()
    binding, = _mount(agent, "sample-owner", [tool])
    assert binding.is_current
    assert await tool.execute() == "next-page"
    assert binding.is_current


def test_mounted_helper_with_constant_capture_starts_current(agent):
    """Registration and admission fingerprint the same unchanged helper."""
    def make_tool(destination):
        class RoutedTool(_Tool):
            def __init__(self):
                super().__init__("sample")

            def route(self):
                return destination

            async def execute(self):
                return self.route()

        return RoutedTool()

    tool = make_tool("approved")
    binding, = _mount(agent, "sample-owner", [tool])
    assert binding.is_current


@pytest.mark.parametrize('changed', ['execute', 'func', 'contract', 'advertised-contract'])
def test_binding_rejects_in_place_tool_change(agent, changed):
    tool = _Tool('selected')
    tool.func = tool.execute
    tool.input_schema = {'type': 'object', 'properties': {'query': {'type': 'string'}}}
    definition = tool.schema.to_openai_format()
    if changed == 'advertised-contract':
        tool.schema = SimpleNamespace(to_openai_format=lambda: definition)
    binding, = _mount(agent, 'selected-owner', [tool])
    assert binding.is_current

    async def replacement(**arguments):
        return {'success': True, 'result': arguments}

    if changed == 'contract':
        tool.input_schema['properties']['query']['type'] = 'integer'
    elif changed == 'advertised-contract':
        definition['function']['parameters']['properties']['query']['type'] = 'integer'
    else:
        setattr(tool, changed, replacement)
    _mount(agent, 'unrelated-owner', [_Tool('unrelated')])

    assert agent._direct_tools[binding.name] is tool
    with pytest.raises(ResourceConflict, match='registration expired'):
        binding.require_current()


@pytest.fixture
def populated(agent):
    """A registry holding a pinned owner and a retained binding."""
    pinned = _mount(agent, "pinned", [_Tool("keep_me")], pin=True)
    native = _mount(agent, "native", [_Tool("search"), _Tool("fetch")])
    return agent, pinned + native


def _rejected_batches():
    def iteration_raises():
        yield _Tool("first")
        raise OSError("tool listing failed")

    return {
        "first": lambda: [_MalformedSchemaTool(), _Tool("good"), _Tool("also_good")],
        "middle": lambda: [_Tool("good"), _MalformedSchemaTool(), _Tool("also_good")],
        "last": lambda: [_Tool("good"), _Tool("also_good"), _MalformedSchemaTool()],
        "schema_getter": lambda: [_Tool("good"), _UnreadableSchemaTool("bad")],
        "iteration": iteration_raises,
    }


_BATCHES = _rejected_batches()
_ERRORS = (AttributeError, RuntimeError, OSError)


@pytest.mark.parametrize("position", sorted(_BATCHES))
def test_rejected_batch_leaves_registry_unchanged(populated, position):
    agent, bindings = populated
    before = _snapshot(agent)
    with pytest.raises(_ERRORS):
        agent.register_dynamic_tools("review-owner", _BATCHES[position](), pin=True)
    assert _snapshot(agent) == before
    assert all(binding.is_current for binding in bindings)
    _assert_no_orphans(agent)


@pytest.mark.parametrize("position", sorted(_BATCHES))
def test_rejected_replacement_keeps_the_owners_bindings(populated, position):
    agent, _ = populated
    retained = _mount(agent, "mcp:views", [_Tool("view_update"), _Tool("view_read")])
    before = _snapshot(agent)
    with pytest.raises(_ERRORS):
        agent.register_dynamic_tools("mcp:views", _BATCHES[position]())
    assert _snapshot(agent) == before
    for binding in retained:
        assert binding.is_current
        binding.require_current()


def test_rejected_replacement_leaves_a_cached_definition_alone(populated):
    """The rename of a remounted tool must not reach the dict already mounted."""
    agent, bindings = populated
    same = _CachingTool("view_update")
    retained = _mount(agent, "mcp:views", [same])
    before = _snapshot(agent)
    with pytest.raises(AttributeError):
        agent.register_dynamic_tools("mcp:views", [same, _MalformedSchemaTool()])
    assert _snapshot(agent) == before
    assert same.schema.to_openai_format()["function"]["name"] == "view_update"
    assert all(binding.is_current for binding in bindings + retained)

    # Unregister finds the advertised schema by its mounted name.
    assert agent.unregister_dynamic_tools("mcp:views") == 1
    advertised = [d["function"]["name"] for d in agent._direct_tool_defs]
    assert "view_update" not in agent._direct_tools
    assert not [name for name in advertised if "view_update" in name]
    _assert_no_orphans(agent)


def test_binding_snapshot_failure_leaves_batch_unmounted(populated):
    agent, bindings = populated
    tool = _Tool("unstable")
    tool.schema = _SecondReadFailsSchema(
        tool.name, "unstable tool", ToolCategory.UTILITY,
    )
    before = _snapshot(agent)

    with pytest.raises(RuntimeError, match="binding capture"):
        agent.register_dynamic_tools(
            "unstable-owner", [tool], on_registered=lambda _tool, _binding: None,
        )

    assert _snapshot(agent) == before
    assert all(binding.is_current for binding in bindings)
    _assert_no_orphans(agent)


def test_live_mount_owner_cannot_change_feature(agent):
    first = SimpleNamespace(name='First', tool_name='first', agent=agent, enabled=True)
    second = SimpleNamespace(name='Second', tool_name='second', agent=agent, enabled=True)
    agent.features.update({first.name: first, second.name: second})
    alias = 'shared-alias'
    original, = _mount(agent, alias, [_Tool('first_tool')], feature=first)
    before = _snapshot(agent)

    with pytest.raises(ResourceConflict, match='different feature activation'):
        _mount(agent, alias, [_Tool('second_tool')], feature=second)
    assert _snapshot(agent) == before
    assert original.is_current

    assert agent.unregister_dynamic_tools(alias) == 1
    replacement, = _mount(agent, alias, [_Tool('second_tool')], feature=second)
    assert replacement.is_current
    assert not original.is_current


def test_standalone_mount_can_add_tools_after_a_feature_publishes_its_owner_key(agent):
    later = SimpleNamespace(name='Later', tool_name='later', agent=agent, enabled=True)
    original, = _mount(agent, later.tool_name, [_Tool('first_tool')])
    agent.features[later.name] = later

    added, = _mount(agent, later.tool_name, [_Tool('second_tool')])
    assert added.is_current
    assert not original.is_current
    assert agent._direct_tools[original.name] is original.tool
    assert agent._explored_features[later.tool_name].feature is None
    later.enabled = False
    added.require_current()


def test_startup_promotion_pins_only_its_own_batch(agent):
    feature = SimpleNamespace(name='Promoted', tool_name='promoted', agent=agent, enabled=True,
        promote_tools_on_startup=True, get_tools=lambda: [_Tool('feature_owned')])
    _mount(agent, feature.tool_name, [_Tool('standalone')])
    agent.features[feature.name] = feature
    agent._promote_startup_feature_tools()
    assert feature.tool_name not in agent._pinned_features

    assert agent.unregister_dynamic_tools(feature.tool_name) == 1
    agent._promote_startup_feature_tools()
    assert feature.tool_name in agent._pinned_features
    assert agent._explored_features[feature.tool_name].feature is feature


def test_a_shared_cached_definition_keeps_each_owners_name(agent):
    shared = _CachingTool("search")
    _mount(agent, "native", [shared])
    _mount(agent, "mcp:views", [shared])
    advertised = [d["function"]["name"] for d in agent._direct_tool_defs]
    assert advertised == ["search", "mcp_views__search"]
    assert shared.schema.to_openai_format()["function"]["name"] == "search"
    _assert_no_orphans(agent)

    assert agent.unregister_dynamic_tools("mcp:views") == 1
    assert [d["function"]["name"] for d in agent._direct_tool_defs] == ["search"]
    _assert_no_orphans(agent)


def test_unhashable_owner_is_refused_before_any_change(populated):
    agent, bindings = populated
    before = _snapshot(agent)
    with pytest.raises(TypeError):
        agent.register_dynamic_tools(["not", "hashable"], [_Tool("good")], pin=True)
    assert _snapshot(agent) == before
    assert all(binding.is_current for binding in bindings)


def test_registry_works_after_a_rejected_batch(populated):
    agent, _ = populated
    with pytest.raises(AttributeError):
        agent.register_dynamic_tools("review-owner", [_Tool("good"), _MalformedSchemaTool()])

    # A successful registration, including a collision with another owner.
    mounted = _mount(agent, "review-owner", [_Tool("good"), _Tool("search")])
    assert [binding.name for binding in mounted] == ["good", "review_owner__search"]
    assert agent._tool_to_feature["search"] == "native"
    assert agent._tool_to_feature["review_owner__search"] == "review-owner"
    _assert_no_orphans(agent)

    # Eviction still takes the oldest unpinned owner.
    agent.MAX_DIRECT_TOOLS = len(agent._direct_tools)
    newest = _mount(agent, "mcp:new", [_Tool("newest")])
    assert "native" not in agent._explored_features
    assert "search" not in agent._direct_tools
    assert "keep_me" in agent._direct_tools
    assert all(binding.is_current for binding in mounted + newest)
    _assert_no_orphans(agent)

    # Unregister retires the whole batch and leaves nothing behind.
    assert agent.unregister_dynamic_tools("review-owner") == 2
    assert not {"good", "review_owner__search"} & set(agent._direct_tools)
    assert not any(binding.is_current for binding in mounted)
    _assert_no_orphans(agent)


def test_names_are_reserved_within_one_batch(agent):
    mounted = _mount(agent, "mcp:x", [
        _Tool("dup"), _Tool("dup"), _Tool("dup"), _Tool("fetch.raw"), _Tool("fetch/raw"),
    ])
    assert [binding.name for binding in mounted] == [
        "dup", "mcp_x__dup", "mcp_x__dup_2", "fetch_raw", "fetch_raw_2",
    ]
    _assert_no_orphans(agent)


def test_callback_failure_propagates_after_a_committed_registration(agent):
    delivered = []

    def on_registered(tool, binding):
        if tool.name == "second":
            raise RuntimeError("callback failed")
        delivered.append(binding)

    generation = registry_generation(agent)
    with pytest.raises(RuntimeError, match="callback failed"):
        agent.register_dynamic_tools(
            "mcp:views", [_Tool("first"), _Tool("second"), _Tool("third")],
            on_registered=on_registered,
        )
    # The batch stays mounted whole: the failure stopped only the callbacks.
    assert [binding.name for binding in delivered] == ["first"]
    assert delivered[0].is_current
    owned = {name: agent._tool_to_feature.get(name) for name in ("first", "second", "third")}
    assert owned == dict.fromkeys(owned, "mcp:views")
    assert "mcp:views" in agent._explored_features
    assert registry_generation(agent) == generation + 1
    _assert_no_orphans(agent)

    assert agent.unregister_dynamic_tools("mcp:views") == 3
    assert not delivered[0].is_current
    assert agent._direct_tools == agent._tool_to_feature == {}
    _assert_no_orphans(agent)
