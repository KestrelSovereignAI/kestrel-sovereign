"""Exercise native process ownership with a private local protocol peer."""

import asyncio
import hashlib
from pathlib import Path
import sys
import tempfile

from kestrel_sdk.resources import ResourceConflict, ResourceOutcomeUnknown, ResourceUnsupported
import pytest

from kestrel_sovereign.visual_computer.aws_ssm import AwsSsmForward
from kestrel_sovereign.visual_computer.aws_ssm_plugin import AwsSsmPlugin, AwsSsmPluginProcess
from tests.unit.visual_computer.test_aws_ssm import (
    original_request as original_request,
    original_worker as original_worker,
    start_response,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("listener_matches", [True, False])
async def test_join_exact_plugin_after_readiness_or_refusal(tmp_path, monkeypatch, original_worker, listener_matches):
    long_temp = tmp_path / ("nested-" * 16)
    long_temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(long_temp))
    program = tmp_path / "local-ssm-peer"
    port = 14441 if listener_matches else 14442
    program.write_text(f"""#!{sys.executable}
import json
import os
import socket
import sys
import time
assert sys.argv[1] == 'AWS_SSM_START_SESSION_RESPONSE'
assert 'test-stream-token' not in ' '.join(sys.argv)
receipt = json.loads(os.environ[sys.argv[1]])
assert receipt['TokenValue'] == 'test-stream-token'
directory = os.environ["TMPDIR"]
assert os.path.samefile(directory, os.getcwd())
assert os.stat(directory).st_mode & 0o777 == 0o700
with socket.socket(socket.AF_UNIX) as listener:
    listener.bind(os.path.join(directory, "4294967295_session_manager_plugin_mux.sock"))
    print("Port {port} opened for sessionId " + receipt['SessionId'] + ".", flush=True)
    time.sleep({30 if listener_matches else 0})
""")
    program.chmod(0o700)
    settings = AwsSsmPlugin(program, hashlib.sha256(program.read_bytes()).hexdigest(), "owned-offline")
    forward = AwsSsmForward(original_worker, "normal", 14441).accept_start(start_response("normal"))
    plugin = AwsSsmPluginProcess(settings, forward)
    try:
        if listener_matches:
            await plugin.open(lambda: None)
            assert plugin._process.returncode is None
            with pytest.raises(ResourceConflict, match="start was already issued"):
                await plugin.open(lambda: None)
            assert plugin._process.returncode is None
        else:
            with pytest.raises(ResourceOutcomeUnknown, match="listener is unconfirmed"):
                await plugin.open(lambda: None)
            assert plugin._process.returncode is not None
            assert not Path(plugin._directory.name).exists()
    finally:
        await asyncio.gather(plugin.stop(), plugin.stop())
    await plugin.stop()
    assert plugin._process.returncode is not None
    assert plugin._forward is None
    program.write_text("changed executable")
    with pytest.raises(ResourceUnsupported, match="executable changed"):
        settings.require_executable()
