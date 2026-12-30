---
type: Architecture Spec
title: Visual inference live acceptance runbook (#3712)
description: 'How an operator with provider access runs the two live acceptance runs that close
  issue 3712 (a cloud model drives a local Docker browser; a local model drives a remote environment),
  what each run must cite, and what still blocks the second run.'
resource: /docs/architecture/testing/VISUAL_INFERENCE_LIVE_ACCEPTANCE.md
tags:
- docs
- architecture
- architecture-spec
- testing
- visual-computer
timestamp: '2026-12-27T00:00:00Z'
status: active
owner: architecture
canonical: false
generated: false
privacy: internal
---

# Visual inference live acceptance runbook (#3712)

This runbook is for an operator who has provider access and can approve paid
runs. It covers the live evidence that closes #3712 ("Route visual
observations through independent inference", part of epic #3703). It does
not cover remote environment conformance (#3715, Runpod #43), artifact
transfer between environments, or the rest of the epic's live checklist.

Architect ruling rv-3712-4 (#3712) asked for it: everything that closes #3712
offline is on `main`, and the only thing left is live evidence that needs
someone with providers.

## What #3712 needs, and where each part stands

| Acceptance clause | Status |
| --- | --- |
| A permitted remote model drives local Docker | Fixture exists; first run 2026-12-26 passed, but before attribution was recorded. Rerun on current `main` (run 1 below). |
| A compatible local model drives remote compute | **Blocked**: no remote environment provider is registered (run 2 below). |
| Local-only refuses remote inference, environment and materialization | Inference: checked inside run 1. Environment: a remote environment is refused unless the host lists `remote` in `permitted_locations` and the agent's processing is `cloud` (the feature's destination check), before any provider is asked or anything is written. Materialization: the runtime repeats both checks before every later use of a session, including the workspace transfer that materialization and saving use, so a remote session admitted under `cloud` is refused once processing leaves it. Both hold offline and need no live run; workspace transfer itself is #3711's. |
| Report actual provider, model, capability and image transport | Recorded on every plan since #4700 and #4706; run 1 must cite it. |
| Runpod vision proven, or explicitly refused with tracked implementation | Refused: core admits a lease only on its provider's statement about the served model, and the Runpod provider states nothing yet, so a Runpod lease is refused with `refused_check: lease_model_evidence`. The provider half is tracked in #4698. No live run needed to close #3712. |

Native vendor computer-use tools are not used: every route gets the same
provider-neutral proposal prompt. The comment that closes #3712 must say so
and cite #4738. It must not claim that native formats are translated
(rv-3712-4 condition 1).

## Before any run

- **Synthetic pages only.** The screenshot goes to the named provider. The
  fixture's page shows a random code and nothing else private. Cloud vision on
  synthetic pages through the remote fixture is permitted by ruling rv-ki82-1
  (kestrel-internal#82).
- **Spend.** The operator holds the spend cap. A plan route (such as
  `openai:plan`) draws on the plan's allowance; an API route is billed per
  call. A paid remote environment (run 2) needs approval of the concrete
  resource, region and spend bound first, as the epic requires.
- **Local models.** The local-inference fixture stays held while LoRA training
  runs on the operator's development Mac (the host that runs the production
  agents). Ask before any local-model run.
- **Never against prod or its agents.** The fixture starts its own keyed host
  in a temporary home. It must never be pointed at the production host
  (port 8888) or the operator's shared Docker daemon.

## The isolated Docker daemon

Both runs use a fresh Docker-in-Docker daemon that no other client touches,
reached only through a relay. This is the procedure Nellie ruled sufficient
(kestrel-internal#84, comment 8103633317).

1. Start `docker:29.10.2-dind` with `--rm --privileged`,
   `-e DOCKER_TLS_CERTDIR=` and the command
   `dockerd --host=unix:///var/run/docker.sock`. With a command given, the
   image adds no TCP listener. Publish no ports, mount nothing from the host,
   and do not mount the outer Docker socket. `/var/lib/docker` is an anonymous
   volume removed with the container.
2. Start the relay (`harness/dind_relay.py` in the operator's custody
   evidence folder for kestrel-internal#84). It serves a unix socket (mode
   0600, in a 0700 directory) and pipes each connection through
   `docker exec -i <dind> docker system dial-stdio`.
3. Check the daemon through the relay: engine 29.10.2, no images, no
   containers.
4. Run the unmodified sandbox verifier,
   `scripts/verify_visual_browser_sandbox.py --output <new directory>`, through
   the relay, with `DOCKER_HOST=unix://<relay socket>` and `DOCKER_CONTEXT`
   unset. It must report `passed: true` and `cleanup_confirmed: true` before
   the product run.
5. After the run, stop the dind container and confirm the container and its
   volume are gone. Stop the relay with SIGINT, not a kill: a killed relay
   leaves its socket behind. If one is left, remove the socket and its
   directory by hand.

## Run 1: a cloud model drives a local Docker browser

The fixture is `tests/integration/test_visual_computer_remote_inference.py`.
It shares its run body (`tests/integration/visual_product_run.py`) with the
local fixture, `tests/integration/test_visual_computer_product.py`. One keyed host drives a real
Docker browser built for the run. A model reads a code that only the screen
shows, and proposes one observation-bound `type` action. The host performs
it, and the resulting document is published as an artifact that outlives the
browser.

Opt in with all four variables. The fixture skips without them:

- `KESTREL_VISUAL_TEST_REMOTE_ROUTE`: the route. Only routes in
  `REMOTE_ROUTE_ADAPTERS` (`tests/integration/visual_remote_checks.py`) are
  accepted; today that is `openai:plan`.
- `KESTREL_VISUAL_TEST_REMOTE_MODEL`: the exact model the route must serve.
- `KESTREL_VISUAL_TEST_EVIDENCE`: a new private directory for the evidence.
  The fixture refuses one that exists.
- `KESTREL_VISUAL_TEST_DOCKER_SOCKET`: the relay socket, as an absolute path.
  Unlike `DOCKER_HOST` above, it is not a `unix://` URL; a URL is refused.

Run it from a clean checkout of current `main` with
`uv run pytest tests/integration/test_visual_computer_remote_inference.py -q`.
Cite `1 passed`, and check that `custody.json` has no `primary_failure`.

The host's whole `[llm]` section is that one route, with nothing to fall back
to. The agent's own privacy mode must allow cloud processing; the fixture
checks this but never grants it.

The fixture checks, and fails without:

- **Local-only refuses first.** With the agent's processing set to `local`,
  planning is refused with HTTP 422 `visual_unsupported` and no inference call
  at all.
- **Every planning call names the route and model**, and at least one
  succeeds. Both checks read the `llm.usage` lines the router logs, and the
  positive check guards the refusal check against a silent logger.
- The action is performed, the document is published, the artifact survives
  the browser's release, and every container and image the run made is gone.

### First run

On 2026-12-26 at 22:54Z, from the operator's lane, at
`f2771da205855572123e8430b55f58f066127a1b` on a fresh dind (evidence:
kestrel-internal#82 and the #4703 comments). The route was `openai:plan` with
`gpt-6.2-sol`, and the result was 1 passed in 31.7 s. Local-only was refused
with 422 and no calls. One cloud call succeeded (2.2 s). Cleanup was confirmed
and the daemon was torn down.

That commit predates the attribution trail (#4700, #4706) and the record-store
refusal (#4710). Its `proposal.json` has no `attribution`. It shows the
procedure works, but it cannot be cited for the "report actual provider,
model, capability and image transport" clause. **Rerun it on current `main`.**

### What to cite from the rerun

From the evidence directory:

1. `custody.json`: `route`, `model`, `privacy_permits_cloud`,
   `local_only_refusal` (status 422, no calls), `inference_calls`,
   `physical_cleanup_confirmed: true`, `artifact_survives_browser_release:
   true`, `source_unchanged: true`, `source_before.revision` (the commit that
   ran) and `source_before.dirty: false`. The revision alone does not prove
   which tree ran: `dirty` counts untracked files too, so run from a clean
   checkout.
2. `proposal.json`: the plan's response.
   - `attribution`: `provider` and `model` (the route and model that saw the
     screenshot, as the service stamped them, never as configured);
     `locality` (`remote`); `image_transport` (for `openai:plan`, a
     `codex_*` value); `vision_admission` (the list of checks that admitted
     the image); and `correlation_id`.
   - `attribution_state`. It must be `first_call`: every model-call row was
     written with its identifiers. `first_call` is also what a plan reports
     when no row was noted at all, so it is necessary but not enough; only the
     rows in item 3 prove it. `metadata_withheld` means the store's
     privacy mode stripped the row's metadata, and `not_recorded` means a row
     failed to write. Either one means the trail cannot be cited, so fix the
     cause and rerun.
3. **The model-call rows for that `correlation_id`.** Architect ruling
   rv-3712-1 condition 6 requires the live run to cite the rows, not only the
   returned `attribution`. Each row carries `locality`, the `correlation_id`
   and an `attempt_id` in its metadata, plus `image_transport` and
   `vision_admission`. The row's `record_labels` hold an HMAC digest of the
   visual session ID, never the ID itself. Run 1 plans through `/plan`, which
   has no step owner, so its rows carry no action label; only a
   `visual_computer_step` adds the action ID's digest.
   - The store must be attached. Since #4710, a plan with no store attached is
     refused before it observes (`visual_attribution_store_unavailable`).
   - The agent's privacy mode must keep row metadata: `normal` or `public`.
     EPHEMERAL, ISOLATED and DEIDENTIFIED drop it, and ANONYMOUS anonymizes
     its strings (#4699 item 5).
   - **No reader yet.** Nothing queries rows by `correlation_id`.
     `ObservabilityStore.query_llm_calls` has no correlation filter, and no
     API endpoint returns rows. Read them once the run has ended from the
     fixture agent's own database, `agent.db` in the test's `tmp_path` (not
     the `home` directory beside it): table `a2a_llm_calls`, matching
     `correlation_id` inside the `metadata` column. pytest keeps only the
     last three base temporary directories, so copy the database into the
     evidence directory before running pytest again. Never open a live
     agent's database to do this.
4. The run's cost: the plan's usage before and after, or the provider's usage
   report for the run window. Write down what is not known.

Not yet checked by the fixture itself: `attribution`, `attribution_state` and
the rows. Until the fixture asserts them, the operator checks them by hand
from the files above.

## Run 2: a local model drives a remote environment

**Blocked.** No remote environment provider is registered.

- Core registers only `local-docker-browser` under the
  `kestrel_sovereign.environment_providers` and
  `kestrel_sovereign.computer_drivers` entry points (`pyproject.toml`).
- `kestrel-cloud-runpod` declares no environment provider entry point.
  Runpod's environment adapter and visual-session conformance are Runpod #43.
- No fixture drives a remote environment yet.

What run 2 needs once a remote environment exists:

- **Approval** of the concrete remote resource, region and spend bound.
- **A local vision model** that the host's discovery shows accepts images,
  served from a machine where local inference is allowed. Not the operator's
  development Mac while LoRA training runs.
- **Configuration:** `[features.visual_computer]` names the remote provider
  and driver and lists `remote` in `permitted_locations`. `visual_model` names
  the local model. `max_hourly_cost_usd` and `max_total_cost_usd` carry the
  approved spend bound: both default to `0`, which refuses every paid quote.
  The agent's processing must be `cloud`, because the feature refuses a
  remote environment otherwise (the destination check in
  `kestrel_sovereign/features/visual_computer/feature.py`).
- **What to cite:** the same items as run 1, with `attribution.locality` set to
  `local`.
- **Its fixture:** the shared run body, with the environment remote and the
  inference local. Writing it belongs with the remote provider's conformance
  work.

## After the runs

- Post the evidence on #3712: the commit and the cited field values, not the
  files. `proposal.json` holds the model's `answer` and the action's text,
  and a row's `record_labels` are private metadata. Name any gap plainly.
- The closing comment on #3712 cites #4738 and says that native vendor tools
  are not used (rv-3712-4).
- Do not publish screenshots, prompts, model responses or credentials. The
  evidence directory stays private.
