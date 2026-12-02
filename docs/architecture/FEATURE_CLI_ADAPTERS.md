---
type: Architecture Spec
title: Feature-Owned CLI Adapters
description: 'Status: **Active**. Introduced by [#1185](https://github.com/KestrelSovereignAI/kestrel-sovereign/pull/1185),
  extended by [#1192](https://github.com/KestrelSovereignAI/kestrel-s...'
resource: /docs/architecture/FEATURE_CLI_ADAPTERS.md
tags:
- docs
- architecture
- architecture-spec
timestamp: '2026-07-24T00:00:00Z'
status: active
owner: architecture
canonical: true
generated: false
privacy: public
---

# Feature-Owned CLI Adapters

> Status: **Active**. Introduced by [#1185](https://github.com/KestrelSovereignAI/kestrel-sovereign/pull/1185),
> extended by [#1192](https://github.com/KestrelSovereignAI/kestrel-sovereign/pull/1192),
> and refocused on local `git` inspection after [#1206](https://github.com/KestrelSovereignAI/kestrel-sovereign/pull/1206).
>
> **GitHub access does not belong here.** The `gh`-based GitHub adapter that
> originally shipped in this feature was removed: GitHub is a remote integration,
> not a local CLI workflow, and core must not carry `gh` tooling. GitHub access
> lives in the optional `kestrel-feature-github` package (httpx against
> `api.github.com`), discovered through the `kestrel_sovereign.features`
> entry-point registry. See
> [GITHUB_FEATURE_DESIGN.md](GITHUB_FEATURE_DESIGN.md).

Feature-owned CLI adapters let Kestrel features use installed command-line
tools through a shared terminal substrate while reusing the user's existing
CLI authentication. Read-only local repository inspection through `git` is the
reference adapter, but the pattern is intentionally broader: cloud CLIs,
package-manager CLIs, and coding CLIs can all use the same contract.

This is not arbitrary shell access. A feature exposes explicit adapter
methods, each method builds an argument vector for a known command, and tools
call those methods through normal `@tool` surfaces.

## Core Shape

The shipped code lives under [`kestrel_sovereign/features/cli/`](../../kestrel_sovereign/features/cli/):

- [`terminal.py`](../../kestrel_sovereign/features/cli/terminal.py) provides
  `TerminalExecutionService`, command result models, output caps, redaction
  helpers, and `CliRisk`.
- [`adapters.py`](../../kestrel_sovereign/features/cli/adapters.py) contains
  `FeatureCliAdapter` plus the local `git` reference adapter.
- [`feature.py`](../../kestrel_sovereign/features/cli/feature.py) exposes
  user/agent tools via `CliFeature`.

The relationship is:

```text
CliFeature tool
  -> FeatureCliAdapter method
    -> TerminalExecutionService.run(TerminalCommandRequest)
      -> executable argv, no shell interpolation
```

Adapters declare their executables and registered command metadata:

```python
class GitCliAdapter(FeatureCliAdapter):
    adapter_id = "git"
    tools = (CliToolDeclaration("git", required=True),)
    commands = (
        CliCommandDefinition(
            "git.status",
            "Read local repository status using `git status --short --branch`.",
            CliRisk.READ_ONLY,
            ("git",),
        ),
    )
```

## Design Rules

### Use argv, never shell strings

Always call `TerminalExecutionService.run()` with `TerminalCommandRequest.argv`
as a list. Do not use shell interpolation, `shell=True`, shell pipes, shell
redirection, or ad hoc string concatenation.

Good:

```python
TerminalCommandRequest(
    argv=["git", "--no-optional-locks", "-C", repo_path, "diff", ref],
    risk=CliRisk.READ_ONLY,
    command_id="git.diff",
)
```

Bad:

```python
TerminalCommandRequest(argv=["sh", "-c", f"git -C {repo_path} diff {ref}"])
```

If a CLI needs complex composition, build that composition inside Python and
pass the final values as argv elements.

### Validate every user-controlled argument

Every value that can come from a user, model, command prefix, or third-party
payload must be validated before argv construction. Validation belongs at the
adapter boundary, not only in the `CliFeature` tool method.

The `git` adapter validates:

- refs as non-empty strings matching a safe ref grammar, rejecting leading `-`,
  NUL bytes, revision ranges (`..`), and the `^@` and `^-` suffixes, which
  name several revisions (`X^-` is `X^..X`). A range is two refs, each
  validated on its own (`base_ref`, `head_ref`); the adapter builds the `..`
  itself and never accepts it from a caller
- pathspecs as relative paths without empty, `.`, or `..` segments, and not
  shaped like a command option
- local repository paths, resolved and constrained to allowed roots (see below)
- `max_count` as a positive integer, capped before use
- `git_remote_heads` patterns as plain ref globs: ref-name characters and `*`

New adapters should add equivalent validators for their own command grammar.

### Parse structured output before redaction

For commands that return JSON, parse raw stdout first and then recursively
redact the parsed values. Regex redaction can corrupt JSON if it runs before
parsing. Build a small adapter-local helper that raises on non-zero exit,
rejects truncation, and parses, then walk the parsed structure applying
`redact_secrets()` to string leaves.

For plain text output (the `git` adapter's case), return
`result.redacted_stdout` or `result.redacted_stderr` directly.

### Treat truncation as non-authoritative

`TerminalExecutionService` caps stdout/stderr while reading process pipes. If a
command result has `truncated_stdout` or `truncated_stderr`, adapter methods
must not present that output as complete evidence.

For authoritative outputs such as diffs, file contents, and status reads,
reject truncation:

```python
if result.truncated_stdout or result.truncated_stderr:
    raise CliAdapterError("command output exceeded the capture limit")
```

If a future tool intentionally returns a preview, name it as a preview and
include `truncated: true` in the data.

### Redact all user-visible command output

Do not return raw stdout/stderr in `ToolResult`, exception messages, logs, or
confirmation text. Use:

- `result.redacted_stdout`
- `result.redacted_stderr`
- `redact_secrets()` for any decoded or recomposed text

This includes failure paths: adapter error messages use redacted stderr.

### Keep risk explicit

Every registered command has a `CliRisk`:

- `READ_ONLY`
- `LOCAL_MUTATION`
- `REMOTE_MUTATION`
- `DESTRUCTIVE`
- `CREDENTIAL_AFFECTING`
- `EXTERNAL_TRANSMISSION`
- `FINANCIAL_OR_BILLING`
- `UNKNOWN`

The shipped `git` adapter exposes read-only commands only. The terminal
substrate fails closed for every non-`READ_ONLY` risk unless an explicit
approval callback approves the exact command request. `CliFeature` wires that
callback to `SecurityFeature.approval_queue` when the security feature is
available.

Approval payloads must be safe to display in the UI before execution. The
shared `CliFeature` approval callback sends a conservative argv summary:
command name and option names are shown, ordinary values become `[ARG]`, and
sensitive option values become `[REDACTED]`.

Do not smuggle mutation into a command declared as `READ_ONLY`. Future mutating
commands must use the correct risk class so the substrate can pause for
approval before process execution.

### Keep availability checks diagnostic

`check_availability()` should detect installed executables and versions via
`which`. It must not read credential stores directly or print secrets.

## Adding a New Adapter

1. Add adapter methods in `kestrel_sovereign/features/cli/adapters.py`, or move
   adapters into a package if the file becomes crowded.
2. Declare required executables with `CliToolDeclaration`.
3. Declare every callable command with `CliCommandDefinition`.
4. Add adapter methods that validate inputs, run argv commands, parse output,
   reject truncation, and redact returned data.
5. Expose feature tools from `CliFeature` in `feature.py`.
6. Add the tool names to `component.yaml` and
   `kestrel_sovereign/data/feature_registry.toml`.
7. Add unit tests in `tests/unit/test_cli_adapter_feature.py` or a dedicated
   adapter test module. Cover the real executable end-to-end (see the Test
   Checklist), not just argv shape against a mocked terminal.
8. Run focused tests and compile checks.

Adapters here are for **local** CLI tools. A capability that talks to a remote
service over the network (GitHub, cloud providers, package indexes) belongs in
its own feature package that calls the service API directly — not in a `gh`/CLI
wrapper inside core. The one network read here is `git_remote_heads`, which
reads ref names from the repository's own configured `origin` (see below).

## Test Checklist

Every adapter should cover:

- the real executable runs end-to-end against a fixture (e.g. a temp git repo),
  not only argv construction against a mocked terminal
- command construction uses the expected argv list
- command metadata uses the correct `CliRisk`
- success path parses and returns structured data
- non-zero command exit returns a useful redacted error
- invalid or malformed output fails clearly
- stdout/stderr truncation is rejected or explicitly marked as a preview
- token-like stdout, stderr, and decoded contents are redacted
- every user-controlled argument rejects option-like values and traversal-shaped
  values when relevant
- command-prefix positional parsing works for every exposed `!command`
- non-read-only commands fail closed without approval and do not spawn
- missing or malformed CLI payloads fail closed

## Reference Adapter

The local `git` adapter is the current reference pattern for read-only
repository inspection:

- `git_status`
- `git_diff`
- `git_log`
- `git_show_file`
- `git_merge_base`
- `git_remote_heads`

These tools validate local repository paths, refs, and pathspecs before
constructing argv. Pathspecs are separated with `--` where the command grammar
allows it. A caller never passes revision-range syntax: a commit range is two
refs, each validated as a single ref, and the adapter composes the range.
The adapter also disables optional git locks and external diff/textconv hooks
for diff reads. Local repository paths are constrained to the current process
working directory plus any roots configured through
`KESTREL_CLI_ALLOWED_REPO_ROOTS`.

### Programs and colour a checkout's config names (F120, #4269, #4274)

These reads run without approval against checkouts an agent can reach, whose
`.git/config` and `.git/info/attributes` a hostile writer may control. Every
git command starts with one shared prefix, `_GIT_HARDENING_ARGS` in
`kestrel_sovereign/features/cli/adapters.py`; a command-line `-c` outranks
every config file. What #4269 and #4274 establish, and all this section claims:

- **fsmonitor:** `core.fsmonitor` is empty, so git runs no fsmonitor hook
  when it refreshes the index.
- **Signatures:** `gpg.program` and `gpg.{openpgp,x509,ssh}.program` are
  empty and `log.showSignature` is false, and every `log` form also passes
  `--no-show-signature`, so no read verifies a signature.
  Verifying one runs the program of the signature's own format, whatever
  `gpg.format` says; git refuses to run an empty program.
- **Filter drivers:** a read of the working tree (`git_status`, and every
  `git_diff` form without `base_ref` and `head_ref`) is refused with
  `working_tree_filter_configured` when the repository's effective config
  defines a filter driver program, before any git command reads the working
  tree. The commit-to-commit `git_diff` is unchanged.
- **Colour (#4274):** `color.ui`, `color.status` and `color.diff` are
  `never`, so git colours no read's output. A per-command key outranks
  `color.ui` (`color.status` for `git_status`; `color.diff` for `git_diff`,
  `git_log` and `git_show_file`), and a key set to `always` colours output
  even into a pipe. `git status` takes no `--no-color`.

This is **not** a claim that no governed read runs a program a checkout
chose. Three exceptions are known and open: #4270 (`core.worktree` points a
working-tree read outside the allowed repo roots), #4271 (in a partial clone,
a read that needs a missing object lazily fetches it, running
`remote.<name>.uploadpack`) and #4272 (`git_show_file` of a gitlink runs
`diff.<driver>.textconv`). The prefix's other entries (`core.hooksPath`,
`core.sshCommand`, `diff.external`, `diff.submodule=short`,
`protocol.ext.allow=never`, `--no-pager`, `--no-optional-locks`) are outside
these claims.

Git passes a tracked file through the filter driver its `filter` attribute
names to compare it, and has no switch to stop that. Before such a read the
adapter lists the effective config, the one the read itself loads: every
scope, `include` and `includeIf` files and a linked worktree's
`config.worktree`, with
`git config --list --null --name-only --show-scope --includes` under the same
prefix and environment. It lists every key rather than ask
`git config --get-regexp '^filter\.'`, which misses a driver whose name is
not UTF-8 under a UTF-8 locale although git still runs it. Any key
`filter.<driver>.clean`, `smudge` or `process` refuses the read, whatever its
value, empty included; the refusal names the first keys and their scopes. The
check fails closed: a `git config` that exits non-zero or times out, a
listing past the capture limit, and one that is not NUL-terminated scope and
key pairs each refuse the read too. Only key names are read, so the size of
the checkout's config never sizes an argv. The check reads the repository's
own config, not a submodule's, so the reads also pass
`--ignore-submodules=dirty` and git runs no `git status` inside a submodule;
a submodule checked out at another commit still shows, its uncommitted
changes do not.

Refusing was chosen over emptying each driver with `-c`, which made the
reads report unchanged converted files as modified and let a checkout's
config size the argv. Its cost: git-lfs set up for a user or a host
(`git lfs install`, which git-lfs's Debian package runs system-wide on
install) defines `filter.lfs` in global or system config, so on such a host
every working-tree read is refused in every repository; the commit-to-commit
`git_diff` still works there. Its limit: the config is read twice, by the
check and by the read, so a driver another process adds in between is not
caught.

### Commit ranges (#4236)

`git_diff` takes `base_ref` and `head_ref` together and runs
`git diff --no-ext-diff --no-textconv <base_ref> <head_ref> -- [<path>]`. The
`--` follows the two refs even without a path, so git reads both as revisions
and never as pathspecs. Without the pair, `git_diff` compares `ref` (or, with
no ref, the index) with the working tree, as before; giving `ref` and the pair
is refused. `stat_only` runs `--stat --summary` instead of the patch, so a
caller can list the changed files first. Plain `--stat` sizes its lines to an
80-column terminal and shortens a long path to `.../tail`, which a caller
cannot pass back as `path`, so the adapter gives an explicit name width past
any path git can hold (a repository's `diff.statNameWidth` cannot narrow it)
and holds the graph to a fixed width. A rename still prints as git's
`{old => new}`. `git_diff` is paged exactly like `git_show_file` (below): the
patch is the text being read, under `content`.

`git_log` takes the same pair and runs
`git log --no-show-signature --no-color --oneline --decorate <base_ref>..<head_ref> --`,
newest first. As in every `log` form, `--no-show-signature` overrides a
repository's `log.showSignature`, which would run its `gpg.program` and print
lines that are not commits, and `--no-color`, like the prefix's colour keys,
keeps its `color.ui=always` from wrapping each hash in escape codes. A range is a closed set, so `max_count` (capped at 100)
bounds it the way it bounds the recent-history form, and the adapter asks git
for one commit more: `truncated` is true when the range holds more commits
than were listed. The list is newest first, so the commits a cut range leaves
out are its oldest. The confirmation says so and gives the next older page:
call again with the same `base_ref` and `head_ref=<oldest listed sha>^`, the
parent of the oldest commit listed, which the result also carries as
`next_head_ref` (null when the range is listed whole). It advises raising
`max_count` only while `max_count` is under 100. `^` follows the first parent,
so a range with merges is not paged exactly that way; `git_diff` with the same
pair and `stat_only` gives an overview of the whole range. A `base_ref` ending
in `.` is refused, because composing it with `..` would produce `...`, the
symmetric difference.

### Origin branch heads

`git_remote_heads` runs `git ls-remote --heads -- <origin URL> <pattern>`.
Only the repository's first `remote.origin.url` is read, never another remote
or a caller-supplied URL (`remote` must be `origin`), and that URL must be a
network URL: `https`, `http`, `ssh` (including the scp-like `user@host:path`
form) or `git`. A local path or `file://` origin would run `git-upload-pack`
in a repository the checkout chose, and `<transport>::<address>` runs a remote
helper, so both are refused. Git takes a URL for that helper form when `::`
follows its leading run of scheme characters, an empty run included (`::x`),
so only that leading `::` is refused. The scheme is compared as written,
because git matches its own schemes case-sensitively and hands any other
spelling (`SSH://`) to a `git-remote-<scheme>` helper.

An IPv6 host is written in brackets: `ssh://git@[2001:db8::1]/r.git`,
`https://[::1]/r.git`, or the scp-like `git@[2001:db8::1]:r.git`. A URL's
host, bracketed or not, is checked by the URL parser, as any URL host is. The
scp-like form reads hostname characters only, and in brackets exactly one more
shape, a plain IPv6 address with no zone index. Git also reads the scp-like
`[host:port]:path`, an IPv4 address or a zone index (`%en0`) in brackets, and
passes what the brackets hold to ssh; any such origin is refused with an error
naming the bracketed scp-like form, and is read once written as an `ssh://`
URL. As git does, the scp-like form takes its host from the first `@[`, even
one in the path, or else from a leading `[`.

The network read loads no repository configuration. The URL is read with
`git config --local`, and `ls-remote` then runs in a fresh, empty scratch
directory with `GIT_CEILING_DIRECTORIES` set to its parent, so git cannot
discover a repository above it. A hostile checkout's `credential.helper`,
`remote.origin.uploadpack`, `core.gitProxy`, `protocol.*.allow` or
`url.*.insteadOf` therefore never applies, while credential helpers and URL
rewrites from the user's own system and global configuration still do. The
hardening `-c` prefix every git command carries sets an empty
`core.sshCommand`, which git treats as set and would run as an empty program,
so the read sets `GIT_SSH_COMMAND`, which outranks it, to
`ssh -o BatchMode=yes`. Any `core.sshCommand`, global or the checkout's, is
therefore ignored; the user's own ssh configuration still applies. The read
runs with `GIT_TERMINAL_PROMPT=0`, and `BatchMode` stops ssh asking for a
passphrase or a host-key confirmation, so a missing credential or an unknown
host fails at once instead of waiting on a terminal.

Like every git command here, the read gets an allowlisted environment, not
the agent's own. It alone also receives what lets the operator's own
`git ls-remote origin` reach origin, when set: `SSH_AUTH_SOCK`, so an ssh
agent still authenticates; curl's proxy variables (`http_proxy`,
`https_proxy`, `all_proxy`, `no_proxy`, each in either case) and CA-bundle
variables (`SSL_CERT_FILE`, `SSL_CERT_DIR`, `GIT_SSL_CAINFO`,
`GIT_SSL_CAPATH`); and the variables that locate the system and global git
config (`XDG_CONFIG_HOME`, `GIT_CONFIG_GLOBAL`, `GIT_CONFIG_SYSTEM`,
`GIT_CONFIG_NOSYSTEM`). The local commands never receive them.

The command is `READ_ONLY`: it reads ref names and cannot
choose where to connect. Git matches the pattern locally and sends origin only
the `refs/heads/` prefix (a packet trace of git 2.50 shows `ref-prefix
refs/heads/` and no pattern). The output, one `<sha>\t<ref>` line per head, is
paged like `git_show_file`.

`git_show_file` returns a file in ranged chunks (#3740). It takes optional
`offset` and `limit`, counted in characters, and returns as much as fits the
orchestrator's tool-result cap (`KESTREL_MAX_TOOL_RESULT_CHARS`) together with
its envelope, measured the way the orchestrator measures it, so no chunk is
replaced by the head-and-tail preview. Each chunk reports `offset`,
`returned_chars`, `total_chars`, `next_offset` (null at the end) and the
`content_sha256` of the whole file. Following `next_offset` from 0 reads every
character, and the chunks joined in order are the file; a changed digest means
the file changed at that ref between calls. An `offset` past the end fails and
reports `total_chars`. The cap is the configured value however small, as the
orchestrator applies it; when not even one character fits beside the envelope,
the read fails and names the cap rather than return a chunk the model would
only see as a preview. The envelope is `kestrel_sovereign.features.paged_text`,
for any tool that reads a text in ranges. Each call still reads the whole file
from git, so the terminal's 1 MiB capture limit bounds what can be paged.

Following `next_offset` costs one model response per chunk, and the tool loop
stops after 45 responses by default. The cap measures the escaped JSON, where
a non-ASCII character takes six characters and one outside the BMP twelve, so
50,000 such characters can need eighty chunks. A chunk that is not the last
therefore also carries `batch_offsets` (starting at `next_offset`) and
`batch_limit`, and its confirmation tells the model to read on with them: a
call at each of those offsets with `limit=batch_limit` returns exactly that
many characters and fits the cap, so a model can make them all in one response
and read on without a gap. With a cap over 12,000 characters no batch is
offered. Batched, 50,000 characters outside the BMP are read in about thirty
responses at the default cap.

A batch's results total at most `MAX_BATCH_CHARS` (24,000 characters, three
results at the default cap). The cap is not the only way a chunk can be lost:
before each model call the orchestrator prunes the turn to the model's context
window, replacing tool results with a stub oldest first, and every call's
arguments and every pruned result's stub stay in the turn. A read of eighty
chunks leaves about 20,000 characters of them. A read does not see how much of
the window its turn has left, so a long read in a small window can have a
batch's first chunk pruned before the model reads it: inside the 32,768-token
fallback window the orchestrator uses for a model it cannot identify, 50,000
characters outside the BMP lose a chunk that way before the end. Sizing a read
to the room its turn has left is
[#3851](https://github.com/KestrelSovereignAI/kestrel-sovereign/issues/3851).
`read_github_file` belongs to `kestrel-feature-github`; paging it is
[kestrel-feature-github#11](https://github.com/KestrelSovereignAI/kestrel-feature-github/issues/11).

## Future Work

Mutating commands such as `git fetch`, cloud deploys, or package publishes can
reuse the substrate approval gate, but each adapter still needs
command-specific validation, focused approval payloads, and tests that prove
the command cannot run before approval.
