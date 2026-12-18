"""``kestrel deploy release`` and ``kestrel deploy lock`` (#4412 L5).

The manager is mocked: the CLI's job is the argument shape, the operator
identity it records, what it prints first, and an exit status that is 0
only for a release that succeeded.
"""

from __future__ import annotations

import argparse
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kestrel_sovereign.cli_deploy import add_deploy_subcommands, cmd_deploy
from kestrel_sovereign.features.deploy.release_ledger import ReleaseOutcome, ReleasePhase
from kestrel_sovereign.features.deploy.stop_the_world import ReleaseFailure, ReleaseResult

DIGEST = "gcr.io/p/kestrel@sha256:" + "2" * 64


def _parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="kestrel")
    add_deploy_subcommands(parser.add_subparsers(dest="command"))
    return parser.parse_args(["deploy", *argv])


def _result(outcome: ReleaseOutcome, phase: ReleasePhase, **extra) -> ReleaseResult:
    return ReleaseResult(
        release_id="rel-20261218-120000-abcdef",
        profile="prod",
        phase=phase,
        outcome=outcome,
        image=DIGEST,
        **extra,
    )


def _run(argv, manager: MagicMock, *, user: str = "operator"):
    with (
        patch("kestrel_sovereign.cli_deploy.DeployManager", return_value=manager),
        patch("kestrel_sovereign.cli_deploy.getpass.getuser", return_value=user),
        patch("kestrel_sovereign.cli_deploy.socket.gethostname", return_value="host-1"),
    ):
        return cmd_deploy(_parse(*argv))


def test_the_verbs_parse():
    args = _parse("release", "prod", "--tag", "v1.2.3")
    assert (args.target, args.profile, args.tag) == ("release", "prod", "v1.2.3")
    args = _parse("lock", "status", "prod")
    assert (args.target, args.profile, args.lock_profile) == ("lock", "status", "prod")
    args = _parse("lock", "clear-hold", "prod", "--token", "7", "--note", "restored")
    assert (args.lock_profile, args.lock_token, args.lock_note) == ("prod", 7, "restored")


def test_a_successful_release_prints_its_id_digest_phase_and_outcome(capsys):
    manager = MagicMock()
    manager.release_profile = AsyncMock(return_value=_result(ReleaseOutcome.SUCCEEDED, ReleasePhase.DONE))
    rc = _run(["release", "prod", "--tag", "v1.2.3"], manager)

    assert rc == 0
    manager.release_profile.assert_awaited_once_with("prod", "v1.2.3", holder="operator@host-1")
    first = capsys.readouterr().out.splitlines()[0]
    assert first == (
        "release rel-20261218-120000-abcdef of prod succeeded: outcome succeeded at phase done"
    )


@pytest.mark.parametrize(
    "outcome, phase",
    [
        (ReleaseOutcome.REFUSED, ReleasePhase.CAPABILITY_CHECK),
        (ReleaseOutcome.ABORTED, ReleasePhase.QUIESCE),
        (ReleaseOutcome.FAILED_HOLD, ReleasePhase.MIGRATE_WAIT),
        (ReleaseOutcome.LOCK_LOST, ReleasePhase.CREATE_REVISION),
    ],
)
def test_any_release_but_success_exits_nonzero_naming_the_phase(capsys, outcome, phase):
    manager = MagicMock()
    manager.release_profile = AsyncMock(
        return_value=_result(outcome, phase, failure=ReleaseFailure(phase, "it broke"), lock_token=4)
    )
    rc = _run(["release", "prod", "--tag", "v1.2.3"], manager)

    err = capsys.readouterr().err
    assert rc == 1
    assert f"did NOT succeed: outcome {outcome.value} at phase {phase.value}" in err
    assert DIGEST in err and f"error at {phase.value}: it broke" in err
    if outcome is ReleaseOutcome.FAILED_HOLD:
        assert "kestrel deploy lock clear-hold prod --token 4" in err


def test_success_whose_record_was_not_confirmed_exits_nonzero(capsys):
    manager = MagicMock()
    manager.release_profile = AsyncMock(
        return_value=_result(ReleaseOutcome.SUCCEEDED, ReleasePhase.DONE, record_error="unconfirmed")
    )
    assert _run(["release", "prod", "--tag", "v1.2.3"], manager) == 1
    assert "record_error: unconfirmed" in capsys.readouterr().err


def test_release_json_carries_the_verdict(capsys):
    manager = MagicMock()
    manager.release_profile = AsyncMock(return_value=_result(ReleaseOutcome.SUCCEEDED, ReleasePhase.DONE))
    rc = _run(["release", "prod", "--tag", "v1.2.3", "--json"], manager)

    document = json.loads(capsys.readouterr().out)
    assert rc == 0 and document["success"] is True
    assert document["release_id"] == "rel-20261218-120000-abcdef" and document["image"] == DIGEST


@pytest.mark.parametrize(
    "argv, words",
    [
        (["release"], "requires a profile name"),
        (["release", "prod"], "requires --tag"),
        (["lock"], "takes one of: status, clear-hold"),
        (["lock", "open", "prod"], "takes one of"),
        (["lock", "status"], "requires a profile name"),
        (["lock", "clear-hold", "prod", "--note", "x"], "requires --token"),
        (["lock", "clear-hold", "prod", "--token", "3"], "--note"),
    ],
)
def test_a_verb_missing_its_arguments_is_refused_before_the_manager(capsys, argv, words):
    with patch("kestrel_sovereign.cli_deploy.DeployManager") as manager_class:
        rc = cmd_deploy(_parse(*argv))
    assert rc == 1 and words in capsys.readouterr().err
    manager_class.assert_not_called()


def test_an_operator_that_cannot_be_named_is_refused(capsys):
    with (
        patch("kestrel_sovereign.cli_deploy.DeployManager") as manager_class,
        patch("kestrel_sovereign.cli_deploy.getpass.getuser", side_effect=OSError("no user")),
    ):
        rc = cmd_deploy(_parse("release", "prod", "--tag", "v1"))
    assert rc == 1 and "cannot tell which operator" in capsys.readouterr().err
    manager_class.assert_not_called()


def test_lock_status_prints_the_records_and_exits_zero_when_read(capsys):
    manager = MagicMock()
    manager.deploy_lock_status = AsyncMock(
        return_value={"success": True, "lock": {"state": "failed_hold", "token": 4}, "requires_operator": True}
    )
    rc = _run(["lock", "status", "prod"], manager)

    assert rc == 0
    manager.deploy_lock_status.assert_awaited_once_with("prod")
    out = capsys.readouterr().out
    assert "state: failed_hold" in out and "requires_operator: True" in out


def test_lock_status_that_cannot_read_exits_nonzero(capsys):
    manager = MagicMock()
    manager.deploy_lock_status = AsyncMock(return_value={"success": False, "error": "store down"})
    assert _run(["lock", "status", "prod"], manager) == 1
    assert "store down" in capsys.readouterr().err


def test_clear_hold_passes_the_token_note_and_operator(capsys):
    manager = MagicMock()
    manager.clear_deploy_hold = AsyncMock(return_value={"success": True, "lock": {"state": "released"}})
    rc = _run(["lock", "clear-hold", "prod", "--token", "4", "--note", "restored"], manager)

    assert rc == 0
    manager.clear_deploy_hold.assert_awaited_once_with(
        "prod", token=4, operator="operator@host-1", note="restored"
    )


def test_a_refused_clear_exits_nonzero(capsys):
    manager = MagicMock()
    manager.clear_deploy_hold = AsyncMock(return_value={"success": False, "error": "not in failed_hold"})
    assert _run(["lock", "clear-hold", "prod", "--token", "4", "--note", "x"], manager) == 1
    assert "not in failed_hold" in capsys.readouterr().err


def test_usage_lists_the_new_verbs(capsys):
    cmd_deploy(_parse())
    err = capsys.readouterr().err
    assert "kestrel deploy release <profile> --tag TAG" in err
    assert "kestrel deploy lock status <profile>" in err
    assert "kestrel deploy lock clear-hold <profile> --token N --note TEXT" in err
