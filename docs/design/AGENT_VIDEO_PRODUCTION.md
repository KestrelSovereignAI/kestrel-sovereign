# Agent video production

Status: design proposal, 2026-12-10

## Goal

Let a Kestrel agent produce and revise viewer-facing tutorial videos from real
application recordings. The agent should be able to work with an editing agent
without asking the user to operate a video editor. Every delivered cut must
retain evidence that the demonstrated application behavior and the finished
video were checked.

## Existing owners

| Concern | Canonical owner |
| --- | --- |
| Application actions, assertions, capture, scene intent, order and deterministic first cut | Kestrel Flight, `NarrationEngine.toCutScenes()` and `flight-render-cut` |
| Non-destructive video timeline, speech-aware cuts, audio joins and captions | Scarlet MCP |
| Export of a specific Scarlet timeline revision | Scarlet local render API |
| Visual review of every exported scene | Kestrel Eye, through `demos/demo_video.py review` |
| Private review upload | `demos/demo_video.py upload-private` |
| Episode lineage, artifact custody and release gate | Proposed Kestrel video production feature |

Scarlet's installed `scarlet-engine mcp` answered a read-only MCP probe on
2026-12-10 and listed 85 tools, including `media_import`, `timeline_propose`,
`dialogue_check_join`, `timeline_crossfade_audio`, and `export_manage`. Its MCP
server follows the latest project by default. A production profile passes the
project ID at startup and omits project switching tools from its allowlist.
Scarlet's `export_manage` tool opens a handoff to the editor. For headless
export, use the local render API with the proposed or approved version ID and
download the resulting MP4. Read the version explicitly when checking a draft.

The isolated integration trial imported the eldercare MP4 into a new Scarlet
project, mounted the three approved tools on a Kestrel agent, proposed a
four-second timeline, and downloaded that version's render. The trial checked
project and version selection, tool registration, and export. The editor still
needs to revise and review the walkthrough's narration.

## Boundary

Extend `kestrel-feature-mcp` with **generic local stdio MCP server support**.
That package manages public HTTPS endpoints, Docker gateway and container servers. The new
transport should supervise an approved local executable, mount its advertised
tools through the existing dynamic tool registry, and unmount them on exit.
The command, working directory, environment and accessible paths must be
operator configured. A transient child failure must not become a successful
tool result. This is a transport change, not Scarlet-specific editing code.

Add a separate `kestrel-feature-video-production` package only for the
workflow Kestrel owns: episode and revision identity, artifact references,
approval state, and verification receipts. It should invoke Flight, Scarlet,
Eye and the existing uploader through their public interfaces. It should not
implement another timeline, another audio pacer, or a second renderer.

The Kestrel agent gives the editing agent an episode brief, source media,
scene order, narration, visual and audio acceptance criteria, and a bounded
Scarlet project. The editing agent returns a timeline revision and exported
cut. Kestrel can request another revision of one scene or a branch of an
episode without regenerating unrelated chapters.

`flight-render-cut` produces the reproducible first cut from the Flight scene
manifest. Scarlet receives that cut for reference and the original scene
clips for editable footage. The final exported cut is then reviewed by Eye.

## Episode contract

Each episode has a stable series ID, episode ID, optional parent episode ID,
revision ID and viewer goal. A revision records:

- Flight script revision, isolated runner configuration, assertions and
  capture manifest;
- ordered scene IDs from `NarrationEngine.toCutScenes()`, with source clip
  hashes, intended narration and action checkpoints;
- voice source, text and timing; Scarlet project ID, mix, timeline version and
  edit decision record;
- exact exported MP4, captions and manifest hashes;
- Eye receipt for those exact bytes, including every scene's outcome; and
- optional Private YouTube review ID, channel and playlist ID.

Generated media, credentials, Scarlet project data and OAuth files stay
outside git. Source scripts, narration, acceptance criteria and runbooks are
versioned. A published or review upload never changes the identity of the
source revision; a new edit creates a new revision and new receipt.

## Gates

1. Flight assertions pass on the intended isolated or authorized demo
   environment. Its capture includes actual application motion and input.
   Assertions stay in verification output, not the viewer narration.
2. Narration is reviewed as viewer instructions before voice generation.
   Acronyms, proper names and UI labels are checked against the application.
   This catches semantic gibberish before it reaches both captions and audio.
3. A listening-capable reviewer checks the rendered audio, including every
   join and ending. Transcript equality alone cannot certify breaths, clipped
   words or pacing. Scarlet's `tools/hear.mjs` verifies that a configured
   listener received the sound using a spoken check phrase. The observations
   must still make sense against the cut. Use `demo_video.py review-audio`
   to bind the verdict to the exact MP4, captions, and manifest.
4. Eye reviews every rendered scene on the exact MP4 and captions. A warning
   or failure goes back to capture or editing; the receipt cannot be reused
   after any byte changes.
5. The uploader accepts only a passing receipt and uploads to the demo
   channel as Private. Public or Unlisted sharing requires the user's approval
   for that specific video.

## First integration slice

1. Extend the existing MCP feature for an operator-approved local stdio
   server, with process lifecycle, tool discovery and failure tests.
2. Connect the installed Scarlet engine in an isolated project and verify a
   Kestrel agent can import a captured clip, inspect its timeline, make one
   reversible edit and export. Use an actual engine in the integration test.
3. Configure Scarlet's hearing helper and use the current eldercare cut as
   the audio acceptance case. An edit is successful only if a listener judges
   the scene joins and ending natural.
4. Define the episode contract and receipt gate in the video feature. Then
   recapture the eldercare walkthrough as real screen video and iterate on a
   Private review copy.

## Licensing and distribution

Scarlet's application source is MIT licensed. A Kestrel distribution that
copies substantial Scarlet code must retain its copyright and permission
notice. The bundled Alex editing skills have a separate MIT notice. Scarlet
also bundles Uhm acoustic filler detection under the Desert Ant Labs
Source-Available License v1.0, which includes attribution, a 100,000 monthly
active devices threshold per platform/model, and other conditions. Do not
assume that the whole application or its bundled models are MIT licensed.

The initial integration invokes a separately installed Scarlet engine over
its public MCP interface and does not redistribute Scarlet or its models.
If Kestrel later bundles either, review every included component and its
distribution obligations before release.

Sources: [Scarlet README](https://github.com/Forward-Future/scarlet),
[Scarlet license](https://github.com/Forward-Future/scarlet/blob/main/LICENSE),
[Alex skills license](https://github.com/Forward-Future/scarlet/blob/main/apps/desktop/src-tauri/licenses/alex-editing-skills.txt),
[Uhm model license](https://license.desertant.com/1.0).
