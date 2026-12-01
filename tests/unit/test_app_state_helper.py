"""``restored_app_state`` puts a shared app's state back exactly (#4297)."""

import pytest
from starlette.applications import Starlette

from tests.shared.app_state import restored_app_state


class _BodyFailed(Exception):
    pass


@pytest.mark.parametrize("fails", [False, True], ids=["returns", "raises"])
def test_added_replaced_and_removed_keys_are_all_restored(fails):
    app = Starlette()
    kept, replaced, removed = object(), object(), object()
    app.state.kept = kept
    app.state.replaced = replaced
    app.state.removed = removed

    def mutate():
        app.state.startup_error = "No agent found"
        app.state.replaced = object()
        del app.state.removed
        if fails:
            raise _BodyFailed()

    if fails:
        with pytest.raises(_BodyFailed), restored_app_state(app):
            mutate()
    else:
        with restored_app_state(app):
            mutate()

    assert set(app.state._state) == {"kept", "replaced", "removed"}
    assert app.state.kept is kept
    assert app.state.replaced is replaced
    assert app.state.removed is removed
