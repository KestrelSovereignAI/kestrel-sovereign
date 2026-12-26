---
name: ask-kestrel-agent
description: >-
  Ask a Kestrel agent (Meridian, Emma, Claw, Nellie, Vigil) a question with the
  `kestrel ask` CLI, and get its answer recorded. Use when a question blocks
  your work and it belongs to an agent's role, or when the user says "ask
  Meridian", "check with Emma", "get a ruling", or "route this to the right
  agent". Covers picking the agent, writing the question, running the ask in the
  background, reading the reply, and the traps (missing --session, clipped long
  text, a busy agent).
---

# Asking a Kestrel agent

The rule and the routing table live in **one place**: the "Keep going; take
questions to the right Kestrel agent" section of kestrel-sovereign's
`AGENTS.md` on main. The production checkout runs a release branch and may not
have it yet. Read it there when you're unsure who to ask:

```bash
git -C /Volumes/data2/projects/kestrel-sovereign fetch -q origin main && \
  git -C /Volumes/data2/projects/kestrel-sovereign show origin/main:AGENTS.md | \
  sed -n '/^## Keep going; take questions/,/^## Kestrel Talon/p'
```

This skill covers the mechanics.

## 1. Write the question

Keep it to the question itself, under about 1,800 characters:

```
<Who you are: session name and role>. <Two or three lines of context>.
Question: <one exact question, or a numbered list of at most four>.
Answer as: <yes or no with conditions | a ruling posted on <repo>#<n> | one line>.
<Paths to any long material, with "read in parts".>
```

Put long material in a file under `/Volumes/data2/tmp/` and give its path.
Agents' file-reading tools return only about the first 2,000 and the last 500
characters of a long text.

## 2. Send it in the background

Run it from the core checkout, as its own Bash call with `run_in_background`.
Never put `&` inside a foreground call.

```bash
mkdir -p /Volumes/data2/tmp/asks && cd /Volumes/data2/projects/kestrel-sovereign && \
.venv/bin/kestrel ask --json --timeout 1800 --session <topic-slug> <Agent> "<question>" \
  > /Volumes/data2/tmp/asks/<topic-slug>.json 2>&1
```

- **`--session` is mandatory.** Without it, the reply can land in another
  caller's conversation with that agent. On 2026-12-26 two sessions' questions
  were answered in one thread. Use a slug that names the topic and the date,
  and reuse it for follow-ups.
- **Order of arguments:** options can come first; then the agent name, then
  the message as one quoted argument.
- **A ruling can take several minutes.** The default timeout is 1,800 s; a
  value of 0 or less waits forever. Do other work while it runs.

## 3. Read the reply

The output file holds HTTP log lines followed by one JSON line:

```bash
grep '^{' /Volumes/data2/tmp/asks/<topic-slug>.json | jq -r '.response, "[\(.provider)/\(.model)]"'
```

The `provider/model` tells you which model answered. Record it when you quote
a ruling, so readers can see which model made it (see the model-rotation
log, `/Volumes/data2/operator-log/model-rotation.md`).

If the agent says it posted on an issue, check that the post is there before
you rely on it. When you pass a ruling on, quote it verbatim; don't paraphrase
it.

## 4. When it goes wrong

| Symptom | Meaning and what to do |
|---|---|
| Connection refused, or HTTP 503 | The host is down or not ready. `kestrel ask` refuses a 503 host. Wait for `/health`; don't fall back to reading the agent's database. |
| No JSON line after the timeout | The agent is busy: asks queue behind its current turn. Check the host log for its active turn before asking again; a second ask adds to the queue. |
| The reply answers a different question | You probably reused another caller's session. Ask again with a fresh `--session`. |
| The reply says a text "came back cut" | Its read tool clipped your file. Split it into parts of about 1,800 characters. |

Never open an agent's live SQLite database to read a reply, and never print
keys or the contents of `.env`.

## 5. Make it findable

The ask is stored in the agent's conversation history under your session id.
It is encrypted at rest when `KESTREL_DATA_KEY` is set, and nothing is kept in
the EPHEMERAL privacy mode. Nothing searches across agents yet, and there is
no shared room (Kestrel Rooms, kestrel-sovereign#4652, is planned). So ask the
agent to post its answer on the issue or in its ledger, and link it from
wherever your own work is tracked.
