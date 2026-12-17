---
type: Architecture Spec
title: Computer Use & File System
description: Optional capability that lets a sovereign agent read, list, write, and
  edit files on the user's machine and run shell commands. Disabled by default. Enabling
  it requires three i...
resource: /docs/architecture/computer_use.md
tags:
- docs
- architecture
- architecture-spec
timestamp: '2026-06-18T00:00:00Z'
status: needs-revalidation
owner: architecture
canonical: false
generated: false
privacy: public
---

# Computer Use & File System

Optional capability that lets a sovereign agent read, list, write, and edit files on the user's machine and run shell commands. Disabled by default. Enabling it requires three independent actions — and even then, every tool call is gated.

Provider-neutral visual sessions and saved outputs are specified in
[Visual computer use and durable artifacts](VISUAL_COMPUTER_USE.md) (#3703).
That work adds separate capabilities; the host filesystem/shell grants below
do not authorize visual or native-desktop control.

## The gate sequence

Every tool call runs through the same sequence. The audit log records every stage that passed and the stage that refused (if any) as a chain like `["privacy", "constitution", "path_safety", "policy", "input_validation", "approval:once:human"]`.

| # | Stage | Where it lives | What enables it |
|---|---|---|---|
| 1 | **Readiness** | `[features.computer_use].enabled` in `kestrel.toml`, plus a successfully-constructed backend | Toml file present and feature `enabled = true`; backend constructed without `CapabilityBlocked` |
| 2 | **Privacy** | `PrivacyConfig.computer_access` | `agent.privacy_config.computer_access = True`. Defaults `False` on every preset; never inherited from a preset name. |
| 3 | **Constitution** | Book II Amendment IX | The agent's constitution markdown contains a `### Amendment IX` section with `[x]` checked next to the capability name. Parser is strict: only lowercase `[x]` counts. |
| 4 | **Path safety** | `path_safety.resolve_realpath` | Reject `..` traversal and embedded NUL bytes. Symlinks are *resolved*, not rejected — the realpath is what the human approver later sees. |
| 5 | **Policy** | `PathPolicy.evaluate` / `BinaryPolicy.evaluate` | Allow-list / deny-list. Deny-list always wins. Allow-list match → `ALLOW` (read with `auto_approve_read`) or `REQUIRE_APPROVAL` (write). No match → `REQUIRE_APPROVAL` so the human can vouch. |
| 6 | **Input validation** *(optional)* | A tool's `pre_approval` hook on `_run_gates` | Tools that need to touch the file before approval (diff previews for `fs-write`, occurrence-finding for `fs-edit`) do that work here. **All file I/O for `fs-write` and `fs-edit` happens inside this stage** so an unauthorized caller never triggers a read. Refusals raise `_PreApprovalRefusal` and are audited. |
| 7 | **Approval** | `SecurityFeature.approval_queue` | A human approves the per-call request inside the approval timeout (default 5 min). |

Privacy and constitution come first because they're call-level and input-independent — they decide whether the call is *eligible* at all, without leaking anything about path layout or policy contents. Path-safety and policy are input validation on the path itself; input-validation is content-dependent validation on the file (diff, encoding, substring presence) and only runs after path is authorized.

Two side effects of this order:

- A missing constitutional grant always surfaces as `constitution:Amendment IX missing grant 'X'`, never as `path_safety:...`, `policy:...`, or `input_validation:...`. A probing agent can't map your allow-list, your symlink targets, or whether a substring exists in a file before it has a grant.
- The `fs-edit` substring oracle (which would let an unauthorized agent confirm "is `password=hunter2` in this file?" via the difference between "old_text not found" and other errors) is closed: every gate failure before stage 6 returns the same constitution/privacy/policy error regardless of file contents.

## Backends

Filesystem reads, writes, and listings always run on the host — the agent is editing your files; that is the point. The backend split governs *shell exec*:

- **`docker`** (default) — wraps the existing `kestrel_sovereign/features/compute/executors/docker_executor.py`. Each shell command runs in a fresh container with `--read-only`, `--network=none`, `--security-opt=no-new-privileges`, memory and PID limits. Same blast radius as the long-running compute feature. `argv[0]` is named to Docker with `--entrypoint` and the rest follow the image, so the program that runs is the one the policy vetted and no word of the vector is re-read as shell grammar. It used to be quoted into a bash script instead, and a bash script reads its first word with a shell's grammar — `eval 'printf HACKED'` ran `printf` having shown the policy only `eval`, which is not a program at all (#3187). Position alone would not be enough: words after an image are appended to whatever `ENTRYPOINT` it declares, which would demote `argv[0]` to an argument of the image's own program.
- **`local`** — direct `asyncio.subprocess.exec` on the host. Refuses to construct unless Amendment IX grants both `shell_execution_sandboxed` *and* `shell_execution_host`. The two-grant model exists so a single permissive amendment cannot covertly widen sandboxed access into host access.
- **`none`** — the file tools only, with no shell execution at all. Needs no shell grant. Every tool needs a backend, and both shell backends refuse to construct without a shell grant, so an agent granted only `filesystem_read` has no working tool unless it uses this one. `shell` is still refused at the constitution gate for an agent without the grant. An agent that later gains a shell grant without the backend being changed is refused right after that gate (`readiness:backend 'none' has no shell execution`), before path, policy or approval, so nobody is asked to approve a command that cannot run.

The backend is selected once at feature init and cannot be swapped at runtime. Any value other than `docker`, `local` or `none` leaves the feature unready (`backend refused init: unknown backend …`). A mistyped `none` is never read as the default, because the default can execute (#3760).

## Tools

| Tool | Capability checked | Approval policy |
|---|---|---|
| `!fs-read <path>` | `filesystem_read` | Auto-approve inside allow-list; human approval outside (the human sees the resolved realpath, including symlink targets) |
| `!fs-list <path>` | `filesystem_read` | Auto-approve inside allow-list; human approval outside |
| `!fs-write <path>` | `filesystem_write` | Always human approval; payload includes a unified-diff preview |
| `!fs-edit <path> <old> <new>` | `filesystem_write` | Always human approval; replaces the Nth occurrence of `old_text` with `new_text`; payload includes a unified-diff preview |
| `!shell <cmd>` | `shell_execution_sandboxed` (docker, none) or `shell_execution_host` (local); never runs on `none` | Auto-approved binaries run without a prompt; unlisted binaries route through the queue (human or scoped auto-approve); deny-listed binaries hard-reject |

A path or binary that matches the deny-list is rejected before the approval queue ever sees it; the approver cannot accidentally widen the deny-list. The binary policy has three states (#1694):

- **Deny-list match** → hard `DENY`. No queue prompt.
- **Allow-list (a.k.a. `auto_approved_binaries`) match** → `ALLOW`. Pre-approved; queue is bypassed.
- **Neither** → `REQUIRE_APPROVAL`. Routes through the ApprovalQueue so the operator (or a scoped auto-approve rule) decides.

Path writes still go through approval regardless of allow-list match — write paths are wider blast radius and never short-circuit.

## Configuration

```toml
[features.computer_use]
enabled = false                       # opt-in
backend = "docker"                    # docker | local | none
allowed_paths = ["~/projects", "~/Documents"]
deny_paths = ["~/.ssh", "~/.aws", "~/.config", "~/.gnupg"]
max_read_bytes = 5_000_000
# Canonical key (#1694). Binaries on this list run without a queue
# prompt — the operator has pre-approved them. Everything not on
# `auto_approved_binaries` and not on `denied_binaries` routes through
# the ApprovalQueue.
#
# Default is deliberately narrow: only inert read-only tools where the
# argv shape can't be turned into arbitrary host work. Interpreters
# (`python`, `node`) and rich CLIs (`uv`, `gh`, `git`) are NOT
# auto-approved by default — they reach the queue so the operator (or
# a scoped auto-approve rule) decides. Operators add to this list to
# broaden the no-prompt set; never blindly copy the broad list below.
auto_approved_binaries = ["ls", "cat", "rg"]
denied_binaries = ["dd", "mkfs", "shutdown", "sudo", "ssh"]
# rm is intentionally NOT on the default deny-list (#1739). Under
# workspace-write, in-workspace rm is silent and out-of-workspace rm
# routes through the ApprovalQueue so the operator can authorize
# specific cleanups. Operators running with auto-mode ON who want rm
# to still prompt should add it explicitly to denied_binaries until
# #1741's ALWAYS_ASK primitive lands.
auto_approve_read = true              # only inside allowed_paths
# Audit log for every tool invocation (allowed AND denied). Path is
# relative to the agent's storage dir (agent_data/<Agent>/); an absolute
# path, or one starting with ~, is used as written.
audit_log_path = ".kestrel/computer_use_audit.jsonl"
# Where `shell(capture_output=true)` writes each run's stdout, stderr and
# manifest. Path is relative to the agent's storage dir, like the audit log.
capture_dir = ".kestrel/computer_use_captures"
# Capture artifact sets whose manifest is older than this are deleted at
# feature initialize and at most once a day after that. 0 disables pruning.
capture_retention_days = 14
```

Because both paths resolve against each agent's own storage dir, two agents on one host never share an audit log or a capture directory. An agent with no storage dir refuses a relative path rather than fall back to the host's working directory, and the feature stays unready until an absolute path is configured (#3279).

Releases before #3279 resolved a relative path against the host process's working directory, so every agent on a host wrote to one `<cwd>/.kestrel/computer_use_audit.jsonl`. That file is not moved or rewritten: it holds several agents' rows interleaved, and splitting it is an operator decision. Startup logs one INFO line naming the legacy file and the agent's new audit log when both exist and differ.

### Narrowing an auto-approved binary to named subcommands

`allow:<bin>` blesses every invocation of a listed binary. For a binary whose subcommands range from reads to writes, that is broader than listing it for reading means. With `git` auto-approved, `git -C <path> reset --hard` runs without a prompt in any read-allowed path, exactly as `git status` does. `auto_approved_subcommands` narrows a listed binary to the invocations it names. Every other invocation routes through the ApprovalQueue, as an unlisted binary does:

```toml
[features.computer_use.auto_approved_subcommands.git]
allow = ["status", "log", "show", "diff", "rev-parse"]  # pre-approved subcommands
value_options = ["-C"]          # leading options that take the NEXT token as their value
flag_options = ["--no-pager"]   # leading options with no value
deny_options = ["--output"]     # after the subcommand, any of these queues the call
```

Parsing fails closed:

- **Before the subcommand,** a token must be exactly a listed `flag_options` entry, or exactly a listed `value_options` entry followed by its value as a separate token. Anything else queues. `git -c core.fsmonitor=<cmd> status` runs `<cmd>`, and a value glued into a flag token (`-C=path`, `-Cpath`) would escape the path policy, which vets only non-flag tokens.
- **After the subcommand,** a long deny option also matches by unambiguous prefix, because git accepts one: `--outp=FILE` is `--output=FILE`. Short deny options match exactly, and bundled short flags are not unpacked. A subcommand with a dangerous short option does not belong in `allow`.

A malformed entry, or one for a binary that is not in `auto_approved_binaries`, refuses initialization rather than loading as no policy. Both the `shell` tool and the codex native-command bridge evaluate the same `BinaryPolicy`. There is no default, so a binary without an entry is allowed whole, as before.

`allowed_binaries` is accepted as a one-release deprecation synonym for `auto_approved_binaries`. If both are set the canonical key wins and a warning is logged; if only the legacy key is set it still works and a deprecation warning is logged. Rename it when you next edit your kestrel.toml.

The toml is looked up in this order: (1) the agent's `storage_path` directory, (2) `<storage_path>/..`, (3) walking up from the source file to the repo root. Per-agent kestrel.toml under `agent_data/<name>/` is the typical home.

The feature can also be disabled via `KESTREL_DISABLED_FEATURES=ComputerUseFeature`.

## Audit log

Append-only JSONL at `audit_log_path`. **One record per tool call**, regardless of whether it succeeded, was denied at any stage, or errored during execution. `fsync` per write. Also forwarded to the existing `record_tool_usage` feedback hook so the knowledge graph stays in sync.

```json
{
  "ts": "2026-04-27T14:11:02.421Z",
  "agent_did": "did:kestrel:0x07D6…",
  "tool": "fs-write",
  "backend": "docker",
  "args": {"path": "/Users/me/projects/foo/bar.py", "bytes": 1234, "diff_preview": "..."},
  "allowed_by": ["privacy", "constitution", "path_safety", "policy", "approval:once:human"],
  "outcome": "ok",
  "duration_ms": 42,
  "error": null
}
```

Denials append `denied:<stage>` to `allowed_by` and set `outcome="denied"`:

```json
{"allowed_by": ["denied:privacy"], "outcome": "denied"}
{"allowed_by": ["privacy", "denied:constitution"], "outcome": "denied"}
{"allowed_by": ["privacy", "constitution", "denied:path_safety"], "outcome": "denied", "error": "..."}
{"allowed_by": ["privacy", "constitution", "path_safety", "denied:policy"], "outcome": "denied"}
{"allowed_by": ["privacy", "constitution", "path_safety", "policy", "denied:input_validation:encoding"], "outcome": "denied"}
{"allowed_by": ["privacy", "constitution", "path_safety", "policy", "denied:input_validation:missing_text"], "outcome": "denied"}
{"allowed_by": ["privacy", "constitution", "path_safety", "policy", "input_validation", "denied:approval:denied"], "outcome": "denied"}
```

`shell` refuses some calls before the first stage runs, and each still writes its one row (#4495): a command `shlex` cannot tokenize is `denied:parse_error`, an empty one `denied:empty_command`, and an invalid `timeout` or `capture_output` `denied:invalid_argument`. The row's `error` says why, and its `args` hold the call's arguments as far as they were parsed:

```json
{"tool": "shell", "args": {"command": "echo 'unterminated", "backend": "local", "timeout": 60, "capture_output": false}, "allowed_by": ["denied:parse_error"], "outcome": "denied", "error": "ValueError: No closing quotation"}
```

Reading those rows back is the canonical way to reconstruct what happened.

## Capture retention

`shell(capture_output=true)` writes `<run_id>.stdout`, `<run_id>.stderr` and the `<run_id>.json` manifest into `capture_dir`. Neither backend puts a cap on their size (#3277), so the feature prunes them: on initialize, and then at most once a day when a run is captured, it deletes every artifact set whose manifest was last written more than `capture_retention_days` ago (default 14; `0` disables pruning).

Pruning only considers direct children of the resolved `capture_dir` that carry the runtime's run-id naming (32 lowercase hex characters). It does not recurse, does not follow a linked manifest, keeps a run whose manifest has not been written yet, and never deletes the audit log, wherever it is configured.

Because pruning keys a set by its manifest, a run that ends without one is cleaned up when it ends instead. If the call is cancelled, or fails before its manifest is written, its stream files, and any partial manifest, are removed before the cancellation or error reaches the caller (#3512).

## Threat model

**What this mitigates:**

- **Path traversal** — `..` segments and embedded NUL bytes rejected before any I/O.
- **Symlink escape** — realpath resolution happens *before* the human approver sees the request. A symlink inside an allow-listed directory pointing to `/etc/passwd` is shown to the approver as `/etc/passwd`, not as the symlink path.
- **Deny-list bypass** — deny-list matches short-circuit the approval flow; the approver never sees a deny-listed path or binary.
- **Accidental host shell exec** — the `docker` backend is the default and reuses the compute feature's vetted container flags. Choosing `local` requires a *separate* constitutional grant.
- **Silent capability widening** — adding a capability requires editing the constitution, which changes its hash, which changes the agent's identity record. There is no way to enable this feature without that change being visible in the inception/continuity audit.
- **Information disclosure via gate ordering** — privacy and constitution stages run before any input is examined. An agent without a constitutional grant cannot probe path layout or policy contents through error messages.
- **Pre-gate file I/O leak** — `fs-write` and `fs-edit` defer all file reads (existence checks, size, encoding, substring search, diff preview) into a `pre_approval` hook that runs only after privacy/constitution/path-safety/policy authorize the call. An unauthorized caller cannot use these tools as an oracle to probe file existence, readability, encoding, or substring presence.

**What this does *not* mitigate:**

- A determined operator can edit Amendment IX, sign the new hash, and grant themselves `shell_execution_host`. The audit log is then your evidence trail. This is the design — sovereignty includes the right to widen one's own grants — and the constitutional and approval layers make every step of that decision a recorded action.
- Approval-fatigue. A user who clicks "approve" on everything trains themselves to approve a hostile-looking call. The deny-list is the safety rail; keep the binary and path deny-lists tight.
- Container escape from the docker backend. The container hardening is what `compute/executors/docker_executor.py` provides; this feature inherits whatever guarantees that gives, no more.

## Enabling, end-to-end

1. Open the agent's `kestrel.toml` (typically `agent_data/<name>/kestrel.toml`), set `[features.computer_use] enabled = true`, choose `backend` (`none` for an agent granted no shell), and configure `allowed_paths`, `deny_paths` and `denied_binaries`. Setting `deny_paths` replaces the default list, so repeat the defaults you want to keep.
2. In the same file, set `[privacy] computer_access = true` (#956). Privacy presets never set it.
3. Grant capabilities for this agent only. Write `agent_data/<name>/CONSTITUTION.md` with an `### Amendment IX` section whose `#### Granted Capabilities` list checks the grants (`- [x] filesystem_read`). Then, with the agent stopped, run `kestrel constitution anchor-overlay --agent-name <name>`. In the default in-process mode that means stopping the host, and with it every agent. The anchor records the overlay's hash on the agent's identity node. Until it does, the integrity audit fails closed on the overlay and the agent enters Safe Mode, so never place an overlay beside a running agent. The anchor is an operator action. It is not signed with the Sovereign root key, so per-agent grants rest on the operator's authority. Granting in `kestrel_sovereign/data/KESTREL_CONSTITUTION.md` instead changes the platform base for every agent; see [Sovereign Constitution Trust Root](security/SOVEREIGN_TRUST_ROOT.md).
4. The first tool call will trigger an approval prompt unless it's a read inside the allow-list.

## Out of scope

- Browser automation
- Anthropic computer-use beta API (screen / mouse / keyboard)
- Web-based file picker UI
- Cross-platform native daemon packaging
