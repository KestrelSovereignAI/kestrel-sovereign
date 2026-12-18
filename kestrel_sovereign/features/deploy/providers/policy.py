"""Shared result and exception policy for deployment providers (#2540).

Each primitive here is one named contract that every backend applies the
same way:

* :func:`offline_status`: what ``get_status`` returns for a service the
  provider has confirmed is not deployed.
* :func:`operation_error`: the error an operation raises when its provider
  call fails.
* :func:`failed_log_fetch`: what ``get_logs`` returns when fetching fails.
* :func:`failed_listing`: what a listing returns when its provider call
  fails. Only ``list_deployments`` degrades to an empty list. A read that a
  release strategy decides on raises instead (rv-4412-1 X4).
* :func:`missing_sdk`: the error naming a provider SDK that is not
  installed.

What stays in each provider: its SDK calls, its operation-specific logging
and its control flow. A provider still writes its own ``try``/``except`` and
its own ``raise`` or ``return``, and takes from here only the value the
contract fixes. A failure is logged on the logger the provider passes, and
the record names the provider's own function and line.

The public results stay plain ``Dict[str, Any]``, by decision. A dataclass
would break every caller that reads them with ``.get`` (``DeployManagerCore``,
the CLI) and every entry-point provider that returns a dict. A ``TypedDict``
return type on :class:`~.base.DeployProvider` would change nothing at runtime,
but a type checker would then reject every third-party override declared
``-> Dict[str, Any]``, which is how the base has always declared them.
"""

from __future__ import annotations

import logging
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, List, Mapping

from ..contract import ContractOperation
from ..models import DeployManagerError, DeployStatus

__all__ = [
    "DECISION_READS",
    "DEGRADABLE_LISTINGS",
    "failed_listing",
    "failed_log_fetch",
    "missing_sdk",
    "offline_status",
    "operation_error",
]

#: Listings whose failure the #2540 policy degrades to "nothing listed".
#: An operator reads them; no release strategy decides on them.
DEGRADABLE_LISTINGS: FrozenSet[ContractOperation] = frozenset(
    {ContractOperation.LIST_DEPLOYMENTS}
)

#: Reads a release strategy decides on (rv-4412-1 X4). Their failure always
#: raises, so an empty result means confirmed empty: ``stop_the_world``
#: treats an empty revision list as a first install, and recovery reads an
#: empty execution search as "no execution found", never as "not submitted".
DECISION_READS: FrozenSet[ContractOperation] = frozenset(
    {
        ContractOperation.LIST_REVISIONS,
        ContractOperation.JOB_OUTCOME,
        ContractOperation.FIND_JOB_EXECUTIONS,
    }
)

# How the failure of each original DeployProvider operation reads. These
# texts are public results, pinned by the provider tests; an operation added
# by the release contract reads "<operation> failed".
_FAILURE_PREFIXES: Mapping[ContractOperation, str] = MappingProxyType(
    {
        ContractOperation.DEPLOY: "Deployment failed",
        ContractOperation.GET_STATUS: "Failed to get status",
        ContractOperation.TEARDOWN: "Teardown failed",
        ContractOperation.GET_LOGS: "Failed to get logs",
        ContractOperation.LIST_DEPLOYMENTS: "Failed to list deployments",
    }
)


def _require_operation(operation: object) -> None:
    if type(operation) is not ContractOperation:
        raise TypeError(
            f"operation must be a ContractOperation, not {type(operation).__name__}"
        )


def _failure_message(operation: ContractOperation, error: BaseException) -> str:
    prefix = _FAILURE_PREFIXES.get(operation, f"{operation.value} failed")
    return f"{prefix}: {error}"


def _logged_failure(
    operation: ContractOperation,
    error: Exception,
    log: logging.Logger,
    *,
    stacklevel: int,
) -> str:
    """Log ``operation``'s failure at ERROR with its traceback; return the text.

    ``stacklevel`` counts frames from the caller of this function, so the
    record names the provider method that handled the failure.
    """
    message = _failure_message(operation, error)
    log.error(message, exc_info=error, stacklevel=stacklevel + 1)
    return message


def _raised_failure(
    operation: ContractOperation,
    error: Exception,
    log: logging.Logger,
    *,
    stacklevel: int,
) -> DeployManagerError:
    if isinstance(error, ImportError):
        # An SDK that imports lazily failed mid-operation: the dependency is
        # missing, which says nothing about the cloud resource.
        return DeployManagerError(f"Missing dependency: {error}")
    return DeployManagerError(
        _logged_failure(operation, error, log, stacklevel=stacklevel + 1)
    )


def offline_status() -> Dict[str, Any]:
    """The status of a service the provider confirmed is not deployed.

    Only a confirmed absence reads as offline; a failed lookup raises
    :func:`operation_error` instead. Each call returns a new dict.
    """
    return {
        "status": DeployStatus.OFFLINE.value,
        "service_url": None,
        "revision": None,
        "health": "unknown",
    }


def operation_error(
    operation: ContractOperation, error: Exception, log: logging.Logger
) -> DeployManagerError:
    """The error ``operation`` raises because its provider call raised ``error``.

    An :class:`ImportError` (an SDK that imports lazily) reads
    ``"Missing dependency: <error>"`` and is not logged. Any other failure,
    a :class:`DeployManagerError` from the provider's own checks included,
    reads ``"<operation's failure prefix>: <error>"`` and is logged on
    ``log`` at ERROR with its traceback. The caller raises the result
    ``from error``.
    """
    _require_operation(operation)
    return _raised_failure(operation, error, log, stacklevel=2)


def failed_listing(
    operation: ContractOperation, error: Exception, log: logging.Logger
) -> List[Dict[str, Any]]:
    """What a listing returns because its provider call raised ``error``.

    A listing in :data:`DEGRADABLE_LISTINGS` (only ``list_deployments``)
    logs the failure like :func:`operation_error` and returns an empty list.

    Raises:
        DeployManagerError: ``error`` is an :class:`ImportError` ("Missing
            dependency"), or ``operation`` is not a degradable listing, which
            includes every read in :data:`DECISION_READS`. A decision read's
            failure must never read as empty (rv-4412-1 X4).
    """
    _require_operation(operation)
    if operation not in DEGRADABLE_LISTINGS or isinstance(error, ImportError):
        raise _raised_failure(operation, error, log, stacklevel=2) from error
    _logged_failure(operation, error, log, stacklevel=2)
    return []


def failed_log_fetch(error: Exception, log: logging.Logger, *, sdk: str) -> str:
    """What ``get_logs`` returns because fetching the logs raised ``error``.

    The failure is logged like :func:`operation_error` and returned, not
    raised, as ``"Error fetching logs: <error>"``.

    Raises:
        DeployManagerError: ``error`` is an :class:`ImportError`; the message
            is :func:`missing_sdk` for ``sdk``, the distribution the provider
            fetches logs with.
    """
    if isinstance(error, ImportError):
        raise missing_sdk(sdk) from error
    _logged_failure(ContractOperation.GET_LOGS, error, log, stacklevel=2)
    return f"Error fetching logs: {error}"


def missing_sdk(distribution: str) -> DeployManagerError:
    """The error raised when the provider SDK ``distribution`` is not installed."""
    return DeployManagerError(
        f"{distribution} not installed. Run: pip install {distribution}"
    )
