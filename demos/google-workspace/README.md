# Google Workspace Flight tutorial

This example records the steps a viewer follows to connect Google Drive to
Kestrel. The Flight script captures the Console and records the narration in the
same order.

## Prepare the demo Console

Use a dedicated loopback Console serving only demo agents. The recording reads
the panel from a running Console with the Google Drive preset and an existing
read-only Drive connection. The fresh demo runner creates a new database, so use
your persistent Google demo profile for this capture.

To provision that profile the first time, create a demo identity with
[`scripts/setup_demo_agent.py`](../../scripts/setup_demo_agent.py) using a new
private `--data-dir` and `--local-llm-only`. Install the MCP feature, enable MCP
OAuth for that agent, and register the Google Web client for the exact loopback
origin and callback. Store the client secret in the file referenced by
`KESTREL_MCP_GOOGLE_CLIENT_SECRET_FILE`. Follow the
[host OAuth configuration](../../docs/architecture/MCP_OAUTH_HOST.md#installation-identity)
and [Google Personal mode setup](https://developers.google.com/workspace/guides/configure-mcp-servers#quick_setup_for_personal_use).

The agent needs this preset if its host already supplies the OAuth registration:

```toml
[features.mcp.config.oauth]
enabled = true

[[features.mcp.config.oauth.connector_presets]]
name = "googleapis.com/drive"
title = "Google Drive"
url = "https://drivemcp.googleapis.com/mcp/v1"
scopes = ["https://www.googleapis.com/auth/drive.readonly"]
```

After first configuring the host, start or restart the dedicated Console.
Choose **MCP connectors → Google Drive → Use connector → Authorize connector**,
complete consent with the demo account, and select **Connect**. A running Console
can connect other Workspace services as their grants are approved. A later
recording can reuse the saved Drive grant. Select **Reconnect** if Drive shows
**Authorized; ready to connect** after a restart.

## Capture, render, and review

Build the current sibling Flight checkout and install the browser as described
in the [demo workflow](../README.md#turn-a-flight-script-into-a-video). From the
Core checkout, set `KESTREL_API_KEY` from the isolated demo Console's private
credential store. Set `KESTREL_URL` to the exact running port:

```bash
export KESTREL_DEMO_SERVER=1
export KESTREL_URL=http://localhost:8897
node demos/google-workspace/capture.cjs
```

The capture verifies the demo agent roster, checks the Drive read-only scope and
the Drive connection's **Connected** status, then emits `spec.json`, seven
screenshots and a narration transcript in `demos/google-workspace/demo-output/`.
The final Console capture focuses the saved Drive card so its Connected status
stays readable after video rendering.
The browser reads only the verified local Console. It leaves the existing OAuth
grant available for another recording. Pass a fresh output directory as the
script's first argument when recording again.

With the existing ElevenLabs key in `ELEVENLABS_API_KEY` and a chosen voice ID in
`ELEVENLABS_VOICE_ID`:

```bash
capture=demos/google-workspace/demo-output
uv run --script demos/elevenlabs_voiceover.py "$capture/spec.json" \
  --voice-id "$ELEVENLABS_VOICE_ID"
npx --no-install flight-render-cut "$capture/spec.json" "$capture/cut"
uv run --script demos/demo_video.py review "$capture/cut" \
  --config demos/google-workspace/rendered.eye.toml
```

This writes the MP4, SRT and Eye receipt beneath the capture directory. Review
the cut locally, then follow the [Kestrel Demo upload instructions](../README.md#review-and-upload-a-rendered-video)
when a private review copy is requested. Keep local OAuth credentials, demo
databases, and generated media in their private or ignored output locations.
