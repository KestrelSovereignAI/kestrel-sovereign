# Kestrel Sovereign — Demos

Each demo lives in its own subdirectory and uses the shared demo helpers.

## Stories vs. vignettes

* **Stories** (`spawn`, `technical`, `falconer`) — multi-act narratives, often
  tens of screenshots. Built for keynote walkthroughs.
* **Vignettes** — short, single-feature demos (~30s, 5–8 screenshots, one
  happy path). Built to ride along with the feature PR that adds them and
  double as e2e regression evidence.

The convention going forward: **a feature PR ships its vignette under
`demos/<feature-name>/`**. Copy `demos/TEMPLATE/` to start a new one.

## Layout

```
demos/
├── shared/
│   └── demo_helpers.cjs     # auth, panel navigation, spawn API helpers
├── run.sh                   # canonical entry point — isolates demo runs
├── TEMPLATE/                # copy this to start a new vignette
├── spawn/                   # Issue #354 — narrated spawn lifecycle (story)
├── technical/               # Track A — DID, Constitution, Memory, Privacy, Sovereignty, Permissions (story)
├── falconer/                # Falconer product demo — Claws → Talon mesh dispatch (story)
├── metrics/                 # Observability dashboard — KPI cards, timeline, duration, distribution
├── feature-store/           # Feature Store — browse features, search, drill into skills
└── tasks/                   # Tasks & Activity — background task queue + real-time activity log
```

Each demo directory contains:

| File | Purpose |
|---|---|
| `demo.cjs` | Playwright-scripted demo |
| `config.cjs` | Playwright config (video on, slowMo, 1440x900 viewport) |
| `eye.toml` | kestrel-eye review config (not every demo has one yet) |
| `narration.md` | Static narration doc (beat-by-beat story) |
| `presenter.md` | Speaker notes for live presentation |
| `demo-output/` | Generated: screenshots, videos, `narration.md` transcript (gitignored) |

## Running a demo

Use `kestrel demo run` for the standard Playwright demos. It spins up an isolated demo agent on its own port.

```bash
kestrel demo run technical
kestrel demo run spawn
kestrel demo run falconer

# Different port if 8900 is busy:
kestrel demo run technical --port 9001
```

The runner:
1. Creates a fresh DB at `agent_data/demo/` via `scripts/setup_demo_agent.py`
2. Starts a dedicated uvicorn on `DEMO_PORT` (default 8900) against that DB
3. Runs the Playwright demo against the isolated server
4. Stops the isolated server on exit (even on failure)

The standard runner isolates database and permission changes:

- `resetDemoAgentDatabases` (the DB wipe, called by the technical demo) refuses any path outside the isolated `KESTREL_DB_PATH` sandbox and refuses to run at all unless `KESTREL_DEMO_SERVER=1`. **No demo can wipe live agent data**, regardless of how it is launched (issue #1973).
- **Every** demo calls `assertIsolatedDemoTarget` in its `beforeAll`, before any mutation — it refuses port 8888, requires `KESTREL_DEMO_SERVER=1`, and (fail-closed) verifies every loaded agent reports `is_demo=true` (issue #1974). A `tests/unit/test_demo_isolation_guard.py` check fails CI if a demo (or the `TEMPLATE`) is missing the guard, so new demos inherit it.

A raw `npx playwright test` against a live instance is therefore rejected outright — every demo aborts in `beforeAll` rather than mutating real data.

Outputs land in `demos/<name>/demo-output/` as screenshots, `narration.md`, and per-test video under `demo-output/playwright/`.
The [Google Workspace tutorial](google-workspace/README.md) is a read-only capture of a persistent demo Console with a previously authorized Google Drive connection.

## Documentation evidence

The generated docs evidence index lives at [`docs/generated/DEMO_EVIDENCE.md`](../docs/generated/DEMO_EVIDENCE.md). Regenerate it after adding, renaming, or removing a demo:

```bash
uv run python scripts/generate_demo_evidence_docs.py
uv run python scripts/generate_demo_evidence_docs.py --check
```

When a user-facing doc describes a UI workflow, link it to the matching `demo.cjs`, `eye.toml`, and generated evidence row so Kestrel Flight and Kestrel Eye can keep the prose honest.

## Vision review (kestrel-eye)

Screenshots are reviewed by [kestrel-eye](https://github.com/KestrelSovereignAI/kestrel-eye) using a cheap vision model.

```bash
kestrel-eye review --config demos/<name>/eye.toml
kestrel-eye run    --config demos/<name>/eye.toml --loop
```

## Turn a Flight script into a video

Use the existing [Core demo index](../docs/generated/DEMO_EVIDENCE.md) or
[Frinz demo scripts](https://github.com/KestrelSovereignAI/frinz/tree/main/demos)
to pick the workflow to record. Run the script through the project's isolated
runner, such as `kestrel demo run feature-store` or `frinz demo run adopt`.
Capture the actions a viewer should repeat. Put test assertions and internal
diagnostics in the test output so each narration line can guide the viewer
through the screen it accompanies.

Core and Frinz install Flight from the sibling `kestrel-flight` checkout. Use
the current Flight source with `toCutScenes` and `flight-render-cut`. Build
Flight before installing the consumer. Install Chromium for capture, FFmpeg
with libx264 and ffprobe for rendering, and kestrel-eye for review.

```bash
npm --prefix ../kestrel-flight ci
npm --prefix ../kestrel-flight run build
npm ci
npx playwright install chromium
```

Keep the existing Playwright actions and `demoScreenshot` calls. Add
`narrator.narrate()` before each capture intended for the cut. In the script's
successful final step, save this spec beside the numbered captures:

```js
const spec = {
  scenes: narrator.toCutScenes('.'),
  audio: 'narration.mp3',
  alignment: 'narration.alignment.json',
};
fs.writeFileSync(path.join(OUTPUT_DIR, 'spec.json'), JSON.stringify(spec, null, 2));
```

Flight expects a capture for each narrated scene, in the script's recorded
order. Adjust scripts with extra screenshots or step notes so the capture and
narration pair up. The paths in the spec are relative to the spec itself. The
[Google capture script](google-workspace/capture.cjs) is a working example.

Use the same spec to generate narration and render. The example below uses
ElevenLabs' [speech-with-timing API](https://elevenlabs.io/docs/api-reference/text-to-speech/convert-with-timestamps)
with `ELEVENLABS_API_KEY` loaded from your secret store. Pass the chosen voice
ID and generate the timed audio into fresh files. Flight can also render
existing audio with matching character timing.
The voiceover generator checks the encoded MP3 duration with FFprobe and bounds
provider timestamp rounding before writing the alignment file.
Write the narration as instructions the viewer can follow. Check the actual
generated speech before release: character timing and an automatic transcript
cannot establish that a name or technical term was pronounced clearly. Keep
precise technical spelling in on-screen guidance when the viewer needs it.

```bash
capture=demos/feature-store/demo-output
uv run --script demos/elevenlabs_voiceover.py "$capture/spec.json" \
  --voice-id "$ELEVENLABS_VOICE_ID"
npx --no-install flight-render-cut "$capture/spec.json" "$capture/cut"
```

Use a separate output folder for each render. A rendered cut contains the video,
caption sidecar, numbered review frames, and a manifest. Flight records UI
motion with Playwright, accepts `narrator.clip(name, file)` in the same scene
sequence as screenshots, and exports three review samples from each motion
scene. Record at the intended viewport resolution; inspect controls and text
at the size viewers will see. Give Eye expectations for every rendered frame
name and the viewer-visible states, such as the
[Google tutorial expectations](google-workspace/rendered.eye.toml).
Fix the Flight script and regenerate the affected cut when a frame fails review.

### Editing a recorded scene in Scarlet

Keep the original capture and use a separate Scarlet project for the scene.
Use the project-pinned MCP tools to inspect the footage and save the edit.
Keep the opening state, visible UI action, and resulting state in that shot.
Trim idle time around the action when narration and footage have different
timing. Enter the new clip in the same Flight scene and render into a new
directory so Eye checks the revised scenes and captions together.

For headless runs, `ScarletVideo` in [scarlet_video.py](scarlet_video.py)
imports footage over loopback and queues a delivery export by the exact saved
project and timeline version. Preserve the returned render ticket before
waiting, so a retry can download the same render by ID. The export includes a
SHA-256 digest for the workflow's artifact record. Read the access token from
the isolated engine's private token file and keep media and tokens out of git.

Pass the source SHA-256 recorded at capture to `import_clip` as
`expected_sha256`. Use the saved receipt from the selected revision.
Computing a new digest from a candidate file would accept a different take
under the same name. Import stages one private copy while checking the
bytes and discards it after the request. Allow disk space for the source.

Use [propose_scene](scarlet_edit.py) for a trim of one recorded shot.
Pass a caller scoped to the agent’s mounted `project_get`, `timeline_get`
and `timeline_propose` tools. Supply the project, imported media, clip ID,
the original brief and an exact source range. A follow-up includes the saved
scene as `previous`. Scarlet updates the edges against that version.
The adapter reloads both versions and checks the clip, media and timing.

After the preview renders, show it beside the existing scene. Pass the
producer’s explicit choice and the preview file and receipt to
`choose_revision`. It checks the parent revision, export binding and digest.
A rejection selects the earlier saved revision. Only the selected revision
can become an input to the next Flight cut. A failed or missing decision
leaves the current episode unchanged. The caller still owns authorization
and must persist the decision and selected revision before advancing.

#### Reproduce the editor handoff

The [design note](../docs/design/AGENT_VIDEO_PRODUCTION.md) distinguishes
the experimental export stage from the planned editing workflow. For the
live integration test, use a private checkout with Core test dependencies,
Workflows with external job links, and [the draft MCP implementation](https://github.com/KestrelSovereignAI/kestrel-feature-mcp/pull/86)
with local stdio profiles. Verify the checkout provides `kestrel_feature_mcp.local`. Set `SCARLET_ENGINE` to the installed engine executable and
`SCARLET_TEST_CLIP` to an isolated 1920 by 1080, 30 fps demonstration MP4
at least seven seconds long. Put a visible action between seconds 3 and 7.
Set `SCARLET_TEST_CLIP_SHA256` from that file’s archived checksum record.
Use a fresh private temporary directory outside git with FFprobe on PATH.

```sh
umask 077
export SCARLET_ENGINE SCARLET_TEST_CLIP SCARLET_TEST_CLIP_SHA256
: "${SCARLET_TEST_CLIP_SHA256:?Set the expected digest from the recording receipt}"
: "${SCARLET_ENGINE:?Set the local engine path}" "${SCARLET_TEST_CLIP:?Set the source clip}"
python -m pytest -q -rs tests/integration/test_scarlet_workflow.py
```

Require both tests to pass. The live test mounts three tools on a disposable
agent, saves a three-second selection, and adds one more second of recorded
lead-in in a second revision. It claims an attempt before requesting a render,
lets the producer lease expire, restarts Scarlet and reopens the Workflows
database. A second worker claims the run. The expired claim is rejected.
The new worker retrieves the single retained export, checks the duration
and digest, records the receipt and releases only that attempt's hold.
It exercises both decisions, a stale parent, a misbound export and a changed
file. Inspect `source.json`, `scene.mp4`, `revisions.json` and `export.json` in the test
directory. Keep only the clip and receipts as evidence. The engine directory contains private state.
An unconfirmed attempt requires reconciliation. Never start a second render
to resolve an unknown outcome. The test invokes the tools directly and does
not exercise natural-language delegation, a host restart or publishing.

## Review and upload a rendered video

Use Flight's [rendered-cut export](https://github.com/KestrelSovereignAI/kestrel-flight#render-a-narrated-cut)
with the captures and timed narration for the walkthrough. Create an Eye TOML
file with one expectation per exported frame (`01.png`, `02.png`, and so on).
Run the rendered cut through Eye and keep its receipt with the MP4:

```bash
uv run --script demos/demo_video.py review demo-output/cut --config rendered.eye.toml
```

The command reviews decoded frames from the MP4 and binds the verdict to the
Flight manifest. It requires a passing review of every frame. The SRT sidecar
remains available for editing and release captions.
Eye checks the pictures. Play the entire rendered MP4 with sound at normal
speed, read its captions, and listen for unclear names and technical terms.
Record the listening result against that exact cut:

```bash
uv run --script demos/demo_video.py review-audio demo-output/cut \
  --reviewer "Reviewer name" --result pass \
  --notes "Listened to the full MP4; names, steps and captions are clear."
```

`upload-private` requires both a passing Eye receipt and this listening
receipt. A failed listening review stays with the failed cut; render into a
new directory for a revision. After upload, play the exact private YouTube
copy with captions enabled:
YouTube may generate its own captions rather than use the MP4's embedded track.
If the voice is unclear, rewrite the narration, generate fresh audio, render a
new cut, and repeat Eye review. A video file cannot be replaced at the same
YouTube URL; mark the old review copy Private and superseded, and upload the
new passing cut. If only YouTube's caption text is wrong, add the reviewed SRT
in Studio before sharing that video.

The separate upload command uses the existing **Kestrel Demo** channel. Set up
a Google OAuth **Desktop app** client in a project with YouTube Data API v3
enabled, then download its client JSON. Store the client and resulting token
files outside the repository. Reuse the existing Kestrel Demo authorization if
it is available in your private workspace. For first-time client setup,
authorize in the browser with the account that owns Kestrel Demo:

```bash
uv run --script demos/demo_video.py authorize \
    --client-secrets /path/to/desktop-client.json \
    --credentials /path/to/kestrel-demo-youtube.json
```

Use those saved credentials for subsequent private uploads:

```bash
uv run --script demos/demo_video.py upload-private demo-output/cut \
    --credentials /path/to/kestrel-demo-youtube.json \
    --title "Connect Google Workspace to Kestrel" --general-audience
```

The command checks the exact channel before upload and prints a Studio link
after YouTube confirms Private visibility. A repeat of the same command
rechecks the existing upload once a video ID is recorded. If YouTube never
returns a video ID, check Studio for the first attempt before starting another.
The review copy starts Private. When link sharing is approved, use YouTube
Studio to change that specific Kestrel Demo video to Unlisted and share its
watch link. The main Kestrel channel is reserved for separately approved
releases. Use the SRT sidecar to add captions in Studio when needed.

## Writing a new vignette

```bash
cp -R demos/TEMPLATE demos/<feature-name>
cd demos/<feature-name>
# Edit demo.cjs (beats), narration.md (the story), eye.toml (expectations)
kestrel demo run <feature-name>
```

See `demos/TEMPLATE/README.md` for the full convention.

Do **not** write demo files into `tests/e2e/`. That directory is for
`test_*.spec.cjs` only.
