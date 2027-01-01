# Kestrel Sovereign — Agent Instructions

See /Volumes/data2/projects/AGENTS.md for global standards.

> **🐢 See [docs/TORTOISE_DOCTRINE.md](docs/TORTOISE_DOCTRINE.md) for the Tortoise Philosophy and coding standards.**

---

## Project Overview

Kestrel Sovereign is a Constitutional AI Agent Framework with cryptographic identity (DIDs). It provides:
- FastAPI server with agent endpoints
- Multi-LLM support (Anthropic, OpenAI, Gemini, Ollama)
- Privacy-preserving agent memory
- Constitutional protections
- GPU cloud deployment (RunPod, Vast.ai, GCP)
- Cloud Run serverless deployment (scales to zero)

## Code Indexes

**Reach for these before searching the tree.** For "where does X live" or "what is in this area", read the index first — it is cheaper and more complete than a blind grep across 2400 files. Direct search is still right for call sites, string literals, and anything an index does not carry.

- [docs/audit/REPO_MAP.md](docs/audit/REPO_MAP.md) — generated per-file index of this repo (every tracked file with a one-line purpose and its public Python symbols; regenerated nightly).
- [docs/ECOSYSTEM.md](docs/ECOSYSTEM.md) — index of all sibling repositories (feature packages, providers, standalone tools), each with its own `AGENTS.md`.

## Key Directories

- `kestrel_sovereign/` - Main package
- `kestrel_sovereign/endpoints/` - FastAPI route handlers (the repo-root `endpoints/` is a backward-compat shim — don't add handlers there)
- `tests/` - Test suite (pytest)
- `docker/` - Docker configurations (13 Dockerfile variants under `docker/`; the repo also has root-level and devcontainer Dockerfiles)
- `scripts/` - Utility scripts (Cloud Run build/deploy is now the `kestrel deploy` CLI; see `docs/deployment/README.md`)

## Running Tests

See the full testing guide: [`docs/architecture/testing/TESTING_GUIDE.md`](docs/architecture/testing/TESTING_GUIDE.md)

To verify a "claimed-done" feature on the **live path** (unit tests are not enough), drive an
isolated test agent — see [`docs/architecture/testing/LIVE_AGENT_DOGFOODING.md`](docs/architecture/testing/LIVE_AGENT_DOGFOODING.md)
("Kite": enable the feature, drive it via the HTTP invoke API with adversarial input, confirm
behavior matches the code, then file → fix via Talon → re-verify).

### Quick Start

```bash
# Unit tests (fast, no dependencies)
./run_tests.py --unit --skip-check

# Integration tests
./run_tests.py --integration --skip-check

# Re-run only failed tests
./run_tests.py --unit --failed

# E2E tests (requires running server)
uv run python -m kestrel_sovereign.server --host 127.0.0.1 --port 8888 &
cd tests/e2e && npx playwright test

# The Playwright subset pull-request CI runs: the Sovereign Console smoke,
# against a fresh isolated instance it creates (never your server), no LLM
uv run kestrel demo smoke
```

### Testing a sibling feature repo: unset `VIRTUAL_ENV` first

```bash
cd /path/to/kestrel-feature-<name>
env -u VIRTUAL_ENV uv run pytest -q     # NOT plain `uv run`
```

`uv run` syncs the **active** virtualenv to the project it is run from. When
`VIRTUAL_ENV` points at this repo's `.venv` (as it does in any shell where
core is active), running a sibling feature's tests silently re-resolves
core's venv to that feature's dependency solution and downgrades whatever
the two disagree on.

Measured 2026-09-06: running the five feature suites in sequence downgraded
`openinference-semantic-conventions` 0.1.35 → 0.1.30 in core's venv.
`openinference-instrumentation` requires `>=0.1.33`, so `phoenix` then fails
to import (`cannot import name 'AnnotationAttributes'`), pytest plugin
autoload aborts before writing a JUnit report, and the release-evidence
runner records a content-free `blocked` — the failure #2853 added
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` to work around.

This is why manual `uv pip install` repairs to core's venv keep reverting:
the next sibling test run undoes them. Unsetting `VIRTUAL_ENV` makes `uv`
use (or create) the sibling's own `.venv` and leaves core's alone.

### Test Pyramid Strategy

Run tests in order: Unit → Integration → E2E. Fix failures before moving up.

## Closing your own loop (agents shipping their own work)

If you dispatched the work, you own it to merge. Nobody is watching the PR for
you, and an agent that stops at "pushed, awaiting review" has handed its work to
a queue with no reader. This is the standing procedure, and it needs no
permission each time, unless Jason has said he keeps the decision (see § Keep
going; take questions to the right Kestrel agent).

### 1. Review your own full diff before asking anyone else to

The gate is **a full-diff review against `main` that printed a verdict**. Which
reviewer produced it is not part of the requirement — name the tool you used.
Two satisfy it:

```bash
cd <worktree> && codex review --base main
```

```bash
cd <worktree> && claude -p --model <model> -- "Review this branch for
correctness defects. Run: git diff main...HEAD. Be adversarial: name failure
scenarios with file:line, and say plainly if you find nothing real rather than
inventing style points." </dev/null
```

Two details in that line are load-bearing, both found the hard way:

* **`</dev/null`** — `claude -p` blocks forever on inherited stdin. Without it
  the run never starts and never fails, and the "silence is not a hang" advice
  below turns a five-second mistake into a 45-minute wait for an empty result.
  Probe it for five seconds before committing to the long form.
* **`--` before the prompt** — `--allowed-tools` is variadic and will silently
  swallow the prompt as one more tool name. The review then runs with no
  instructions and returns something plausible.

**Run the review on the current Opus by default, and escalate only with a
reason.** The default reviewer is the current Opus (`claude-opus-5-5` as of
2026-11-18). The strongest model is not the default: Fable costs far more, and
a rule that reaches for it on every diff spends it on diffs that don't need it.
Escalate to Fable when you can name the reason: a security or tenancy
boundary, a large or cross-repo diff, or an Opus verdict you have grounds to
doubt. For a design question, ask Meridian, the architect, who takes rulings
on Fable. When you escalate, state the reason in the turn output.

What still matters is not dropping *below* the default: a weaker reviewer
silently makes the gate weaker without making it look weaker. Probe the model
you mean to use first — five seconds:

```bash
claude -p --model <model> -- "Reply with exactly: PROBE_OK" </dev/null
```

An unavailable model fails loudly and distinctively
(`[claude-code:unrecognized_model]`), so a probe that returns `PROBE_OK`
settles it and a probe that does not tells you to escalate, not to downgrade.
Do not infer availability from the host's model catalog: that answers a
different question, the two have disagreed, and on 2026-09-07 a 1269-line diff
was reviewed on `claude-opus-4-6` because `claude-opus-5` was believed
unavailable when a probe would have returned `PROBE_OK` for it.

If you do end up below the default, that is a gate condition to declare in the
turn output alongside the verdict — not a detail to mention afterwards.

**As of 2026-09-06 the Codex CLI is unavailable, so use the Claude form.** This
is why the gate names the requirement and not a command: an outage in one
reviewer must not make the merge gate unsatisfiable, and a rule written around
one tool's argv stops being true the moment that tool changes or goes away.

**The verdict must arrive whole, and that is a separate gate.** `shell`
tokenizes with `shlex` and hands an argv vector to a backend — no shell
interprets the string (#3129). So `> review.txt` is not a redirect, it is a
literal argument; `... | tail` is not a pipe, it is three extra arguments to a
command that then prints everything and exits 0; and `cd <worktree> && ...` is
refused as shell grammar before anything runs.

**#3243 gives `shell` the two constructs that line needed**, performed by the
runtime rather than by a shell it does not have. Two parameters:

* **`cwd=<worktree>`** — replaces `cd <worktree> &&`. Policy-checked, and
  relative paths in the command resolve against it.
* **`capture_output=true`** — replaces `> review.txt`. stdout and stderr are
  written to runtime-owned files, by default under the agent's own storage
  dir, and deleted after `capture_retention_days` (default 14); the result
  carries `stdout_path`, `stderr_path` and a `manifest_path`, and the inline
  text becomes a bounded preview showing the head *and the tail*, so a verdict
  at the end of a long review is visible without opening the file. On the
  **local** backend the child writes to the file directly and there is no cap
  on it. On the **docker** backend — which is the DEFAULT — each stream is
  likewise written to its file as the container produces it, as raw bytes,
  with no cap on the file (#3277); `max_output_bytes` (1 MiB unless
  `[features.computer_use.docker].max_output_bytes` says otherwise) bounds
  only the copy kept in memory. Check `complete`, as below, rather than
  assuming the file is whole.

The manifest records what ran, where, how it ended, which backend ran it
(`backend` — the result itself does not carry it), and the git `HEAD` before
and after. **A verdict is about one tree.** During the 2026-08-31 run the head
moved three times in eight hours; `git.head_moved` is how you can tell a
verdict was about a tree that no longer exists, and re-running is the answer
when it is `true`.

**A truncated or timed-out review is a gate FAILURE, not a verdict** — the same
shape as the dead-reviewer case above: plausible text, no completed judgement.
Read **`complete`** on the result. It is the conjunction of every way the run
could be less than whole — timed out, stdout clipped, stderr clipped, or a
writer still holding the pipes (`writers_remaining` anything but `false`,
which is what a review that daemonizes leaves behind) — so checking it cannot
be satisfied by remembering only one of them, and the same field is on the
manifest. All four are named here deliberately: a `complete: false` whose
reason you cannot name is the case this paragraph exists for. Such a run now also comes back PARTIAL rather than
OK even when the process exited 0 — "the process exited 0" and "the work
finished" are different claims, and only the second is a verdict.

Until #3243 shipped this paragraph asked you to check `truncated_stdout`, which
`shell` computed in the backend and **never put in its result**. The rule was
unfollowable, not merely hard. If a rule here names a field, and the field is
not in what you get back, that is a defect to file, not an instruction to
approximate.

**Measured 2026-09-09, running the form once end to end on the LOCAL
backend.** A 3.2 MB review captured to a file came back `complete: true` with
the artifact at 3,348,905 bytes — past the 1 MiB ToolResult cap this was filed
against — and a 4,222-character preview carrying both the opening line and the
closing `VERDICT:` line, so the verdict was readable without opening the
file. The
same command killed at a 2-second timeout came back PARTIAL with
`complete: false`, rc −9, and an error saying the output must not be read as a
finished result. A run that committed while it ran recorded
`git.head_moved: true` with differing before/after SHAs. Every field named in
this section was present in the result with that spelling.

What that run did NOT cover: it called `shell` directly rather than through
the tool executor, so the approval queue and the LLM-facing schema are still
unexercised; and it ran on the local backend, so it said nothing about docker.
Review round 12 caught that generalisation — one backend's measurement written
up as an unqualified promise — which is the same defect this section warns
about two paragraphs down.

**Measured 2026-10-07 on the DOCKER backend (#3277)**, against a live daemon
and `alpine:3.19`, with 3,348,905 bytes of `/dev/urandom` (not valid UTF-8).
Through `shell` the run came back `complete: true` with an artifact of exactly
that size; through the backend directly, a second run's artifact had the
SHA-256 the container's own `sha256sum` printed. On the code before #3277 the
same two runs wrote 1,900,500- and 1,899,855-byte files — the first 1 MiB,
decoded with replacement and re-encoded — and `shell` came back PARTIAL. Like
the local run, this called `shell` directly, not through the tool executor.

Note when you first use this that `capture_output` is advertised to the model
as a *string* (its annotation is `bool | str`, which no JSON schema type
fits); `"true"` is accepted and coerced, and anything else is refused by name
rather than silently read as false.

**Against `main`, not against your last iteration.** Talon's per-run review sees
only that run's diff, so a PR spanning a failed run plus a resume has never been
seen whole by anything. Every defect a human reviewer found in agent-authored
PRs through 2026-08-25 lived across exactly that boundary.

Either form takes 10–45 minutes and **buffers its output**, so silence is not a
hang. A review that times out exits 0 with no verdict — no findings printed is
not the same as no findings, and only the second means clean.

Exit status is not a verdict anywhere on this surface, and it has produced at
least five distinct false greens: a wrapper returning 0 while its own summary
says `Blocked: 1`, `git ls-remote` returning 0 for "no match" exactly as for a
hit, and a piped gate reporting the status of the last command in the pipe.
Read the verdict, never the code.

### 2. Act on what it finds, and verify by mutation

Reproduce each finding before fixing it; a finding's pointer can be wrong while
its claim is right, and the reverse. Then for every guard you add, break it
deliberately and confirm a test fails naming it. A test written straight after a
fix tends to exercise exactly the path just patched — so mutate the **wiring**
too (does the producer still call the thing?), not only the line you changed.

If three rounds find the same defect one door over, the rule is keyed on a
proxy. Stop fixing doors and ask what the doors have in common.

### 3. Say what you did NOT verify

Name the gaps in your own work: suites not run, sandboxes that refused, claims
resting on inference rather than measurement. A completeness claim you cannot
demonstrate is worth less than an honest boundary.

### 4. Merge when the gates are met

Merge your own PR when **all** of these hold:

- CI green (every required check, not just unit tests)
- a full-diff review against `main` (codex or claude — see above) came back
  with **a printed verdict** and no unaddressed P1
- every finding you fixed has a test that fails without the fix

Choose the merge method based on the commits. Squash exploratory commits that
form one change. To preserve meaningful, tested commits, use GitHub's default
merge commit; `scripts/docs_verify.py audit --activity` reads its PR number.
Rebase merge needs verifier support first. The review and CI gates still apply.

If a gate is not met, say which one and what you need. Do not sit silently on a
finished branch: record a blocker AND say so out loud in your turn output,
because a blocker nobody reads is a blocker nobody acts on.

### 5. End every turn takeover-ready

Jason, 2027-01-01: every Talon run and every scaffolding or builder session
ends in a state where any agent can take over. What lives only in a session's
context dies with the session; the ticket does not.

When a turn leaves work open, post a **STATE** comment on the lane's ticket or
PR before the turn ends. Work with no ticket or PR, such as a local PRD batch,
names its STATE destination (a tracking issue) before it is dispatched;
without one, it is not dispatched. Post the STATE also when the run failed,
timed out or stopped early, because that is when a successor needs it most. When the worker cannot
post because it was killed (a hard timeout returns no worker output), whoever
dispatched it posts the STATE from the last durable checkpoint, saying which
fields it could not verify. A STATE says:

- **Done**, with links: PRs, merge SHAs, comments.
- **Left**, in order.
- **Owner and blocker** for each item left: who acts next, and what they wait on.
- **Where the work is**: clone or worktree path, branch, head SHA, pushed or not.
- **The exact next step**, written so a fresh session can run it.
- **Monitors** the lane relies on (a session cron, a background watch), with
  the command to recreate them, since they die with the session.

A new STATE supersedes the last one; link the previous one rather than
scattering partial notes. A STATE kept only in session context, a local file
or turn output is not a STATE.

A STATE follows the same publication rules as everything else the lane
writes. It never relaxes them:

- **Talon runs.** A STATE about a Talon run is published on GitHub only
  through Talon's own publication gate, which decides per write whether the
  run is restricted. Restriction can come from a linked PR as well as from the
  ticket's label. Nobody posts a Talon run's STATE with `gh` or any other path
  around that gate. When the gate restricts the run, or its decision is not
  available (the run died, or you are not the engine), the full STATE goes to a
  private (kestrel-internal) tracking issue. A local report or job log does not
  count. Any public notice is left to the gate, and the public ticket gets at
  most a pointer to the private issue.
- **Private disclosure.** A fix under private disclosure posts its STATE on the
  private tracking issue, never on a public one.
- **Refused threads.** Where a gate refuses without writing (Talon's author
  gate on an unverified thread), the STATE goes to the operator's own tracking
  ticket, never to the refused thread.
- **Sensitive inputs.** Commands and monitor prompts are quoted with
  placeholders for credentials, private test inputs and prompts that a
  runbook keeps private. The originals stay in an access-controlled location
  that the STATE names.

### What you already have

Unrestricted `shell` (arbitrary `timeout`, no upper clamp), `git`, `gh`, and
both `codex` and `claude` on PATH. Almost nothing here is a capability you lack; it is a procedure
that has to survive the turn boundary, which is why it is written down here
rather than remembered.

## Keep going; take questions to the right Kestrel agent

Work until the task is done or a question blocks you. "Waiting on X" is not a
stopping point while X runs: do the work that doesn't depend on X, and check
back. When a question does block you, ask the Kestrel agent whose job it is.
Jason is not the default place for questions. Route to him only what is his,
through the operator session: the one coordinating Claude Code session that
talks with Jason, listed among peer sessions as "Main Kestrel Scaffolding
Agent".

| The question is about | Ask |
|---|---|
| Strategy, product direction, architecture, a design or policy ruling, a choice between options | **Meridian** (architect) |
| Development management for Kestrel and Frinz: priorities, who owns what, which lane or session takes a job, dispatch | **Emma** |
| Whether work goes out beyond your own PR: publish a package, put a fix on prod, change an agent's tool permissions (this row, not Meridian's, covers permission changes) | **Emma**, who gets Nellie's audit when it loosens a fence. Vigil runs the update and restart that a prod fix needs |
| How a Talon job the fleet dispatched is implemented: its run state, its branch | **Claw** (dispatches the fleet's Talon work on Emma's orders) |
| An independent second opinion: auditing evidence, a ruling that loosens a fence, whether a finding is real | **Nellie** (critic) |
| Fleet health, restarts, daily operations | **Vigil** |
| Money, accounts, signatures, consent to share private data, a decision Jason has said he keeps | Jason, through the operator session, which holds the list of what he has kept: ask it before treating a decision as his |

Ask one agent, the right one. Don't fan a question out to the whole team.

**Finished work does not wait on Jason.** Unless he has said he keeps the
decision, pushing, opening and merging your own PR need no one's permission:
the gates in § Closing your own loop are the approval. Beyond
your own PR, a decision with an owner other than Jason in this table is not
his, even when it publishes a package or puts a fix on prod, unless he has said
he keeps it. Ask the owner, act on the answer, and tell Jason what was done. A
list of yes-or-no questions for Jason about pushes, releases or deploys he has
not kept is the failure this section exists to prevent: on 2026-12-28 an
operator session held a dozen reviewed changes for him that he could not
answer and had never asked to decide.

### How to ask

The full procedure is the `ask-kestrel-agent` skill in
`.claude/skills/ask-kestrel-agent/SKILL.md`. Install it for Claude Code and
Codex by linking that folder into `~/.claude/skills/` and `~/.codex/skills/`.
In short, run it from the host's own checkout, never from a worktree:

```bash
cd <host checkout> && .venv/bin/kestrel ask <Agent> --session <topic-slug> --json --timeout 1800 "<question>"
```

From a worktree, the CLI treats the worktree as the project, finds no agents,
and reports "Agent '<name>' not found".

- **Always pass `--session`.** Without it, the reply can land in another
  caller's conversation with that agent. On 2026-12-26 two sessions' questions
  were answered in one thread. Name the topic in the slug, for example
  `phoenix-port-ruling-20261226`, and reuse it for follow-ups.
- **Make the question stand alone.** Say who you are, give the context in two
  or three lines, ask the exact question, and say what form of answer you
  need: yes or no with conditions, or a ruling posted on issue N.
- **Point to long material; don't paste it.** Agents' file-reading tools
  return only about the first 2,000 and the last 500 characters of a long
  text. Give a file path and ask for it to be read in parts, or split it into
  files of about 1,800 characters.
- **Expect a reply to take minutes.** Run long asks in the background instead
  of blocking your turn.
- **Know whose authority the ask carries.** Today an ask is sent with the
  host key, so the agent records it as coming from the Sovereign. Per-agent ask
  keys (README § "Give Claude Code or Codex its own ask key") narrow that, but
  only on a host running a release that supports them. On an older host,
  setting `KESTREL_ASK_API_KEY` is silently ignored.
- **Ask for the answer to be recorded** where the next session will find it:
  on the issue, or in the agent's own ledger. A ruling that exists only in a
  chat reply is lost at the next turn boundary.

### Where it is kept

Each ask is a turn in that agent's own conversation history, under the
session id you passed. With `KESTREL_DATA_KEY` set, conversation history is
encrypted at rest; README § Encryption at Rest gives the limits. The agent can
recall it later, and an operator can read it through the conversation API.
That holds only in the default privacy mode:
- EPHEMERAL keeps nothing;
- ISOLATED keeps it only temporarily;
- DEIDENTIFIED stores no conversation rows until Safe Harbor evidence exists;
- ANONYMOUS stores a copy with personal details redacted.

Two things are missing: search across agents, and a shared room for a
discussion between several agents or a private one. Kestrel Rooms (#4652) is
the planned home for both. Until it lands, keep one session per topic and post
the outcome on the issue.

## Kestrel Talon (GitHub Issue Processor)

The in-agent control surface is owned by the independently installed
[`kestrel-feature-talon`](https://github.com/KestrelSovereignAI/kestrel-feature-talon)
package. Its companion coding engine is the separately installed
[`kestrel-talon`](https://github.com/KestrelSovereignAI/kestrel-talon) CLI.
Neither package is a dependency of `kestrel-sovereign`; core boots cleanly when
they are absent and has no bundled coordinator fallback.

### Quick Start

```bash
# Process a specific issue
kestrel-talon claim --repo owner/repo --issue 42 --backend codex --codex-model gpt-5.5

# Multi-iteration for complex issues
kestrel-talon claim --repo owner/repo --issue 42 --backend codex --codex-model gpt-5.5 --max-iterations 5

# PRD batch mode
kestrel-talon batch --prd prd.json
```

The external Talon feature has its own runtime control surface. Use
`talon_get_config` / `talon_set_config` to manage mutable Talon preferences
such as default backend/model, while operator policy remains in
`[talon.policy]`. Talon runtime is intentionally separate from Kestrel chat
LLM routing: `backend="codex"` uses ChatGPT/Codex OAuth, `backend="claude"`
uses Claude OAuth or API billing according to `auth_lane`, and
`backend="opencode"` delegates provider selection to OpenCode config. Omit
the Codex model unless you need to pin one; Talon/Codex should otherwise use
its current default model.

### Test evidence gates (review loop)

Running tests is a **first-class evidence gate**, not just a habit. The
loop has three gates owned by three layers:

- **Implementation** — Talon runs targeted tests before PR handoff and
  reports what it ran in the PR. The `talon.job_complete` signal *reserves*
  `test_evidence` / `ci_status` fields for this, but the coordinator does
  **not** populate them today (they default to empty and are never
  assigned) — so don't rely on those fields carrying evidence; the
  load-bearing gate is the reviewer-side check below.
- **Review** — the Sovereign reviewer runs independent verification via
  the `talon_verify` tool (allowlisted test commands run without
  prompting; everything else is approval-gated). Result states:
  `passed` / `failed` / `blocked_by_policy` / `blocked_by_user` /
  `blocked_by_sandbox` / `tooling_error`. A sandbox/policy block is
  **never** reported as a user denial unless the approval record says so.
- **Merge** — CI is the repository merge gate.

Restart/update (RestartCoordinator) is **not** part of this — it is only
the deployment primitive. Full runbook:
[`docs/architecture/testing/TEST_EVIDENCE_GATES.md`](docs/architecture/testing/TEST_EVIDENCE_GATES.md).
Verification layer:
[`kestrel_feature_talon/verification.py`](https://github.com/KestrelSovereignAI/kestrel-feature-talon/blob/main/kestrel_feature_talon/verification.py).

### Closing issues from a PR

GitHub only auto-closes an issue when a closing keyword appears
**immediately before each issue reference**. In a comma list the keyword
binds to the *first* reference only — `Closes #12 (A), #13 (B)` closes
**#12 and leaves #13 open**. Always repeat the keyword per issue:
`Closes #12. Closes #13.` (A comma list silently stranded #1577/#1580 as
open after they shipped in #1585.)

### Environment Variables

```bash
GITHUB_TOKEN=ghp_...              # GitHub PAT with repo access
ANTHROPIC_API_KEY=sk-ant-...      # Claude API key (only for auth_lane=api_key)
GITHUB_HUMAN_REVIEWER=username    # Human for blocked issues (optional)
```

## Common Tasks

### Refreshing your dev checkout

After someone else lands a PR you need locally — or after your own PR merges and you want the agents on a dev host you own to pick it up — run a single verb. On the shared production host, don't run it: every update there is a prod update, so Emma decides and Vigil runs it.

```bash
kestrel update                    # git pull + install + reconcile + feature sync + restart all agents
kestrel update Emma               # restart only one named agent
kestrel update --dry-run          # preview (incl. the reconcile plan); mutate nothing
```

What it actually does:

1. `git pull --ff-only` in the source checkout (NOT `KESTREL_HOME`), as its two halves: the pre-pull checks fetch once, and the pull fast-forwards to exactly the commit they judged (#3832). Refuses on modified TRACKED files only — untracked `kestrel.toml.backup-*` etc. are ignored. `--allow-dirty` bypasses.
   - **Preflight** (#3702), before the pull when features will sync: a `.kestrel-host-features.toml` window that excludes the version the incoming `uv.lock` pins (read from git at the revision the pull lands on) refuses the update, naming each entry. Every restore in step 3 is held to both, so it could only fail — after `uv sync` had pruned the packages it restores. Same check: `kestrel feature sync --preflight [--lock-revision REV]`. A package the lock covers is best declared `pypi = ""`: the lock decides its version.
   - **Unrecorded extensions** (#4127), before the pull when the install runs `uv sync`: an extension package that sync would uninstall (asked of uv, `uv sync --dry-run --output-format json`, on the project files at the revision the pull lands) that the host manifest does not declare, that no agent's `features` allowlist would reinstall once it is gone, and that nothing reinstalled requires, refuses the update. An editable one counts as kept only when the manifest declares it. The refusal prints the manifest entry that records each one; `--continue-on-error` updates anyway. `kestrel feature install` and the console install append the installed copy's entry to the manifest, and the console's remove takes it out, so this only catches installs made before they did, or by hand. The update that first pulls this check in still runs the old install step and does not check: record such installs before it.
2. Install step **auto-detects** by `uv.lock` presence:
   - With `uv.lock` → `uv sync --active` (refreshes deps from lock + prunes anything not in it).
   - Without `uv.lock` → `uv pip install --python sys.executable -e .`.
   - Targets the venv that owns the running `kestrel` binary even under systemd/cron (`VIRTUAL_ENV` force-set from `sys.prefix`).
3. `kestrel feature sync` restores any out-of-tree feature packages (`kestrel-feature-*`) that `uv sync` pruned, then warns about every locked package it leaves below `uv.lock`, naming both versions and what forced it (report only, #3324).
4. **Reconcile** the host venv against `union(all [agents.*].features) + the mandatory features`. The per-agent allowlist is a *filter*, not an *installer*, so reconcile installs any feature class an agent names but the venv lacks, and updates the rest. Update mode per feature comes from the `.kestrel-host-features.toml` source map: `editable = "/path"` → `git pull --ff-only` the checkout; `pypi = ">=x,<y"` → `pip install --upgrade` within the pin. A class no installed package, bundled feature, or registry entry provides is a hard error (no blind fallback). `--no-features` skips this step (and `feature sync`); `--prefer-source` / `--prefer-pypi` bulk-override the mode.
5. Compare the venv against core's `uv.lock` and print every installed package whose version differs (report only, #3502). Steps 3 and 4 already hold every feature install to the lock's versions, so a mismatch here means something installed around them.
6. `kestrel restart` brings agents back so they see the new install.

Any step's failure short-circuits the rest — a half-applied update never reaches the restart phase. The install hands the remaining steps to a fresh interpreter (`kestrel update … --no-pull --no-install`, #3702): a process keeps every module it imported after `git pull` / `uv sync` replaces it on disk, and on 2026-10-19 that killed `feature sync` with every feature package pruned. The pull does not hand off: until the install, the pulled code need not import against the installed packages, so the old interpreter drives the install. The first update that pulls this change in still runs the old code; if it fails after `uv sync`, run `kestrel update` again (not `git pull && kestrel update`, which starts the new code on the old packages). Full reference in [`README.md` § Pulling in upstream changes](README.md#pulling-in-upstream-changes-kestrel-update).

### Adding a new endpoint
1. Create the handler module in `kestrel_sovereign/endpoints/` (e.g. `mything.py`) exposing `router = APIRouter()`.
2. Export it from `kestrel_sovereign/endpoints/__init__.py` (add `from .mything import router as mything_router` and append it to `__all__`).
3. Wire it in `kestrel_sovereign/server.py`: add it to the `from kestrel_sovereign.endpoints import (...)` block and add `app.include_router(mything_router)`.
4. Add tests in `tests/`.

> The repo-root `endpoints/` and `server.py` are backward-compat shims — do **not** add code there; the canonical modules live under `kestrel_sovereign/`. Feature-contributed routers mount dynamically through the feature system rather than this manual path.

### Modifying agent behavior
1. Check `kestrel_sovereign/agent.py`
2. Review constitutional protections in `kestrel_sovereign/constitution.py`
3. Run the constitution tests: `pytest tests/unit -k constitution`

### Working with signals (anything that wakes the bird)

The bird wakes via **signals** dispatched through
`SignalDispatcher`. Heartbeat ticks, scheduled cron tasks, A2A peer
task completions, and external webhooks (Stripe deposits, etc.)
are all signals.

- **Design spec**: [`docs/architecture/SIGNAL_DISPATCHER.md`](docs/architecture/SIGNAL_DISPATCHER.md)
- **Adding a new source**: [`docs/architecture/SIGNAL_SOURCES_GUIDE.md`](docs/architecture/SIGNAL_SOURCES_GUIDE.md) (walkthrough + cycle-detection worked examples)
- **All current sources**: [`kestrel_sovereign/signals/sources/`](kestrel_sovereign/signals/sources/) — grep here to see exactly what wakes the bird
- **Hooks ≠ signals**: hooks intercept work in flight, signals originate work. The dispatcher module docstring covers the distinction loudly.

### Scheduling recurring work (`schedule_add` task names)

`schedule_add` only accepts a `task_name` the scheduler can actually
execute, and **rejects unknown names at creation time** (#1618) — a typo
or unregistered name no longer silently enters the schedule and then
fails every tick with `Unknown task`. A valid task name is one of:

- a **built-in cron source** in
  [`signals/sources/scheduler.py`](kestrel_sovereign/signals/sources/scheduler.py)
  `CRON_TASKS` — e.g. `memory_consolidate`, `wait_reconcile`,
  `restart_coordinator`, `trash_retention`, `github_pr_watch`; or
- a **tool exposed by a loaded feature** (its `get_tools()` name).

The rejection error lists every currently-valid name, so the live set is
always discoverable from a failed `schedule_add`. `github_pr_watch`
(#1618) polls a GitHub PR/issue and emits a `github.pr_activity`
COGNITION signal only when a watched field changes (state, merge,
comments, checks) — args travel in the scheduled task's `args_json`
(`repo`, `pr`/`issue`/`number`, optional `triggers`). Legacy `notify` is ignored:
an agent-owned watcher dispatches locally and may not forge a peer into its
signal target or causation chain.

#### Scheduling your own follow-up turn (`self_followup`)

An intention formed inside a turn ("verify PR N once CI settles, then merge")
does not survive the turn boundary on its own. `self_followup` (#3101) is the
one-shot cron source that carries one across: it is the only COGNITION entry in
`CRON_TASKS`, so the deadline fires a *genuine turn* with the intention text
rendered into its prompt — not a liveness ping, not an echo.

```python
# Programmatic call. This is the ONLY form that carries an intent
# containing spaces -- see the surface limitation below.
schedule_add_deadline(
    delay_seconds=1200,
    task_name="self_followup",
    args_json='{"intent": "check whether CI on PR 3096 went green, then merge"}',
)
```

Give the deadline exactly one way — `run_at` (absolute, needs an offset) or
`delay_seconds` (relative, resolved against the scheduler's database clock).
`args_json` takes only `intent`; the scheduler fills the rest of the payload.

**Surface limitation (#3112).** The `!schedule deadline` chat command cannot
express this call. `AgentTool.parse_command_args` binds strictly by position and
never reads `key=value`, so a `key=value` line lands the literal string
`"delay_seconds=1200"` in `run_at`. Positional form fares no better here:
`args_json` is declared `str` (not `object`) and is not the final parameter, so a
JSON payload containing spaces is split on whitespace and smeared across
`misfire_policy`, `misfire_grace_seconds`, `idempotency_key` and `delay_seconds`
-- and it parses *without error*. Only a whitespace-free `args_json` survives the
chat surface, which the `intent` payload never is. Schedule a follow-up
programmatically until that is fixed.

Two bounds are deliberate and are enforced as **refusals at schedule time**,
never as a silent downgrade — an accept that produces no turn is worse than an
explicit refusal:

- **Single hop.** A follow-up turn — or any turn it causes, such as the
  completion wake of an A2A task it sent — may not schedule another
  follow-up. A persisted row starts a fresh causation chain, so
  `allow_self_loops=False` cannot see this case; `SchedulerFeature` refuses it
  by walking the waking signal's causation chain.
- **One-shot only.** A recurring self-followup is a standing order to spend on
  turns forever.

A follow-up scheduled from a turn is bound to that turn's session and comes back
`USER_VISIBLE` there: the chat pane, or, from an autonomous wake turn, the
session the dispatcher minted for that wake's chain (#3429). One scheduled
outside any turn stays `INTERNAL` and log-only. A bound follow-up whose source
could not surface is refused rather than fired into a blank pane (#2877/#2922). Use
`!schedule self-followups` to see every follow-up with its outcome — a dropped
turn is recorded `missed`, never filed alongside genuine successes.

In a volatile privacy mode (EPHEMERAL / ISOLATED / DEIDENTIFIED) a follow-up is
refused at schedule time and at fire time, and no reader returns a stored
execution result for any task: `schedule_history` and the follow-up projection
show status and timing, with the text withheld.

#### Coding workflows and provider ownership

Core retains the provider-neutral `stalled_work_rescue` workflow registrations
used by the Workflows feature. Talon-specific signals, pipeline definitions,
wait providers, and safe recurring-schedule helpers are owned by
`kestrel-feature-talon`. Consult that package's runbook before enabling recurring
coding work. Core's generic scheduler and workflow dispatch surfaces do not
provide a direct coding fallback; irreversible dispatch and closure still
require the feature-owned consent and evidence gates.

### Working with LLM providers
1. Config in the `[llm]` section of `kestrel.toml`. Legacy standalone `llm_config.toml` was retired in epic #938 — run `kestrel migrate-llm-config` to fold a legacy file in.
2. Provider implementations in `kestrel_sovereign/llm/`

### Deploying to Cloud Run
1. One-time: `uv run kestrel deploy secrets sync` (creates GCP Secret Manager entries from `.env`)
2. Build: `uv run kestrel deploy build --tag <tag>` (builds + pushes both images to GCR; `latest` is refused)
3. Deploy: `uv run kestrel deploy dev --tag <tag>` or `uv run kestrel deploy prod --tag <tag>`
4. Or push a `v*` tag to trigger `.github/workflows/deploy.yml` automatically (which calls the same Python entry points)

Whether a deploy to prod happens is Emma's decision (§ Keep going; take questions to the right Kestrel agent).

Profiles, secrets, and env vars are configured in `deploy_config.toml`. See `docs/deployment/README.md` for the operator runbook.

---

## Authoring multi-agent Workflow scripts

When using the Workflow tool with multiple stages (typically `observation → diagnosis → synthesis`), the synthesis stage tends to drift more confident than the upstream evidence — diagnosing a bug correctly and then asserting *state* (merged, shipped, closed) that observation never reported. That's narrative smoothing, and it caused [#1484](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/1484).

Rules for synthesis prompts in any workflow script:

- **Quote upstream observation fields verbatim** before asserting state. Format: ``<observation-agent> reported `<field>: <value>`. Therefore <claim>.``
- **No state claims beyond what observation returned.** If observation didn't return `merged_sha`, don't claim a merge.
- **Distinguish diagnosis from state.** Diagnosis = *what the bug is* (be confident if upstream supports it). State = *what has happened in the world* (strictly observational).
- **Don't infer state from diagnosis.** A correct-looking fix does not imply the fix has shipped.

See [`docs/development/WORKFLOW_AUTHORING.md`](docs/development/WORKFLOW_AUTHORING.md) for the full convention, the reference synthesis prompt template, and the `#1479` incident the rule was filed from.

---

## 📚 Lessons Learned (Case Studies)

### Model Selection System - What NOT to Do

The model selection system became a maintenance nightmare because quick fixes accumulated:

**What happened:**
1. Someone needed to set a model → added `set_default_model()`
2. Later, mandate system needed → added `set_model_preference()` in mixin
3. Later, simpler API needed → added ANOTHER `set_model_preference()` that shadows the first
4. Each endpoint/feature reimplemented "get current model" logic slightly differently
5. Nobody consolidated → 3 ways to set, 4 places with duplicate fallback logic

**The result:**
- User sets model via UI → calls one method
- User sets model via command → calls different method
- API endpoint checks → uses yet another path
- Actual LLM routing → checks a fourth place
- Nothing stays in sync!

**The fix (Feb 2026):**
- Consolidated to ONE source of truth: `llm_service.get_model_preference()`
- All callers now use the same method
- Removed duplicate fallback logic from 4 places
- Deleted legacy methods that used wrong APIs

**The lesson:**
Before adding a new method, SEARCH for existing ones. If one exists, EXTEND it.
If you find yourself copying logic, EXTRACT it to a shared function first.
