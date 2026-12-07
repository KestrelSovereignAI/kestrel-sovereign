"""Keep the session's git location variables out of the test process (#4376).

``GIT_DIR`` names the repository a git command acts on, whatever its working
directory. A test that runs ``git init`` in ``tmp_path`` with ``GIT_DIR`` and
``GIT_WORK_TREE`` inherited does not create a repository there: it
re-initializes the one ``GIT_DIR`` names and writes
``core.worktree = $GIT_WORK_TREE`` into its config. On 2026-12-04 that
repository was a linked worktree of an operator checkout, whose config writes
land in the shared ``.git/config``, and every git command in that checkout
failed once the temporary work tree was removed.

``scrub_git_environment`` removes those variables. ``tests/conftest.py`` calls
it as it is imported, before collection, so a git child started by a test, a
fixture of any scope or a module import finds its repository from its working
directory. A test that needs one of these variables sets it itself, with
``monkeypatch.setenv`` or in the ``env`` it passes to the child.

Not covered: a variable a test sets, and a git child given an explicit ``env``
built from somewhere other than ``os.environ``.
"""

from __future__ import annotations

from collections.abc import MutableMapping
import os

#: The variables git itself treats as belonging to one repository: the list
#: ``git rev-parse --local-env-vars`` prints (git 2.x), which is what git
#: clears before it runs a command in another repository.
REPOSITORY_VARIABLES = frozenset({
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_CONFIG",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
    "GIT_DIR",
    "GIT_GRAFT_FILE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
    "GIT_REPLACE_REF_BASE",
    "GIT_SHALLOW_FILE",
    "GIT_WORK_TREE",
})

#: Every ``GIT_CONFIG*`` variable: the ``GIT_CONFIG_KEY_<n>`` /
#: ``GIT_CONFIG_VALUE_<n>`` pairs can set ``core.worktree`` as a config file
#: would, and ``GIT_CONFIG_GLOBAL`` / ``GIT_CONFIG_SYSTEM`` name the files a
#: ``git config --global`` or ``--system`` in a test would write.
CONFIG_PREFIX = "GIT_CONFIG"


def is_scrubbed(name: str) -> bool:
    """Whether ``name`` is a variable the test process must not inherit."""
    return name in REPOSITORY_VARIABLES or name.startswith(CONFIG_PREFIX)


def scrub_git_environment(
    environment: MutableMapping[str, str] | None = None,
) -> list[str]:
    """Remove git's location variables from ``environment``; return their names.

    ``environment`` is ``os.environ`` unless given. The names are returned
    sorted, without values.
    """
    if environment is None:
        environment = os.environ
    removed = sorted(name for name in environment if is_scrubbed(name))
    for name in removed:
        del environment[name]
    return removed
