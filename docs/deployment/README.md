---
type: Runbook
title: Deployment Operations
description: How to build, deploy, and update Kestrel Sovereign on Cloud Run.
resource: /docs/deployment/README.md
tags:
- docs
- deployment
- runbook
timestamp: '2026-06-18T00:00:00Z'
status: active
owner: documentation
canonical: false
generated: false
privacy: public
---

# Deployment Operations

How to build, deploy, and update Kestrel Sovereign on Cloud Run.

## Commands

All deployment operations run through the `kestrel deploy` CLI — a Python
entry point that works on Linux, macOS, and Windows (no bash required).
Configuration lives in [`deploy_config.toml`](../../deploy_config.toml);
the CLI is a thin wrapper over `DeployManager` and the build/secrets ports.

| Command | Purpose |
|---|---|
| `uv run kestrel deploy build --tag <tag>` | Build + push single-agent and multi_agent images to GCR, and print the digest each pushed |
| `uv run kestrel deploy build --tag <tag> --target kestrel-multi_agent` | Build + push the multi_agent image only |
| `uv run kestrel deploy build --tag <tag> --profile <profile>` | Build + push the one image a profile deploys, from the profile's `dockerfile`, to that profile's registry (the Azure path, and any application's own image) |
| `uv run kestrel deploy dev --tag <tag>` | Deploy `[profiles.dev]` (multi-agent host) to `kestrel-dev` |
| `uv run kestrel deploy prod --tag <tag>` | Deploy `[profiles.prod]` to `kestrel-prod` |
| `uv run kestrel deploy multi-agent-dev --tag <tag>` | Deploy the standalone multi_agent profile |
| `uv run kestrel deploy secrets sync` | One-time / on-rotate: push `.env` values into GCP Secret Manager, and print the version each one pinned |
| `uv run kestrel deploy status` | List active deployments |
| `uv run kestrel deploy logs <profile>` | Tail Cloud Run logs |
| `uv run kestrel deploy teardown <profile>` | Delete a deployed service |
| `uv run kestrel deploy health <profile>` | Probe the service's `/health` endpoint |
| `uv run kestrel deploy release <profile> --tag <tag>` | Release a `strategy = "stop_the_world"` profile: quiesce, migrate once, gate and promote a new revision ([Stop-the-world releases](#stop-the-world-releases-kestrel-deploy-release)) |
| `uv run kestrel deploy lock status <profile>` | Print the profile's release lock and its latest release record |
| `uv run kestrel deploy lock clear-hold <profile> --token <n> --note <text>` | Clear a `failed_hold` after checking the database, acknowledging the release that left it |

Run `uv run kestrel deploy --help` for the full flag set.

## Release contract: tags, digests and pinned secrets

A release names exact objects (#4412 L2). This holds for every backend.

**Tags.** `--tag` is required for both `build` and a profile deploy, and
it must be concrete (`v1.2.3`, `dev-abc1234`). `latest`, `current` and an
empty tag are refused, because each names whatever was pushed last. A
build pushes one tag only; there is no `:latest` co-tag.

**Digests.** After the push, the build asks the registry for the digest it
holds for that tag, over the registry's HTTP API. The digest is never
computed locally or parsed from build output. A multi-platform build must
read back an image index. A deploy repeats that read and sends the backend
`<repository>@sha256:...`, so the revision runs exactly the bytes the tag
named at deploy time. The deploy result reports it as `image`.

**Building for a profile.** `kestrel deploy build --tag <tag> --profile
<name>` builds exactly one image, the one that profile deploys:

- **Name.** It is `[manager].image_name` (default `kestrel`), with
  `-multi_agent` appended for a `deployment_mode = "multi_agent"` profile.
  This is the same name whose digest `kestrel deploy <profile>` and
  `kestrel deploy release <profile>` read back for the tag.
- **Dockerfile.** It is the profile's `dockerfile`, relative to the build
  context. Unset, it is `docker/Dockerfile.multi_agent` for a multi_agent
  profile and `docker/Dockerfile.cloudrun` otherwise. A non-string or
  empty value is refused by name. Mind its ignore file: BuildKit uses a
  `<Dockerfile>.dockerignore` beside the named Dockerfile in place of the
  root `.dockerignore`, which is what keeps `.env` and `credentials/` out
  of the build context. A Dockerfile a profile names should have no such
  file, or one that keeps those exclusions.
- **Hooks.** Only the `[[build.pre_build]]` hooks whose `images` name that
  image run.

Without `--profile` the build is unchanged: Kestrel's two images,
`kestrel` and `kestrel-multi_agent`, from their fixed Dockerfiles, which is
the path `deploy.yml` runs. An application with its own image, such as
Frinz, sets `[manager].image_name` and the profile's `dockerfile` in its
`deploy_config.toml` and builds with `--profile`.

**No credential in a build.** A build gets no BuildKit `--secret`, no
`--ssh` and no credential `--build-arg`. A Dockerfile that needs a private
input reads it from the `kestrel-prebuild` named build context. A
`[[build.pre_build]]` hook in `deploy_config.toml` stages that context
before the build:

```toml
[[build.pre_build]]
name = "github-app-wheel"            # lowercase letters, digits, hyphens
images = ["kestrel-multi_agent"]     # the images it stages for
command = ["uv", "tool", "run", "--from", "pip", "pip", "wheel", "--no-deps",
           "--wheel-dir", "wheels",
           "git+https://github.com/KestrelSovereignAI/kestrel-feature-github-app.git"]
outputs = ["wheels"]                 # relative paths the command creates
```

Each hook runs without a shell, in a fresh empty directory, on the machine
running the build. It uses that machine's own credentials; here, the git
credential that can read the private repository. Only the declared
`outputs` are copied into the context, and a symlink or special file in
them is refused. The build refuses two mismatches by name: a Dockerfile
that reads `kestrel-prebuild` with no hook staging for its image, and a
hook for an image whose Dockerfile never reads it. `Dockerfile.multi_agent`
installs the `kestrel-feature-github-app` wheel this way. The
`--no-multi-arch` path runs `docker build` with `DOCKER_BUILDKIT=1`,
because named contexts need BuildKit.

**Naming the build context.** A hook that needs the repository being built
names it with the one placeholder, `{build_context}`. Every occurrence, in
any `command` element and as often as it appears, becomes the absolute
path of the build context: the project root `docker build` builds from,
which is the directory `kestrel deploy build` runs in. It is plain string
replacement, not a format string. Any other `{` or `}` in a `command`
element, such as a mistyped `{build_contxt}`, is refused by name when the
config loads. There is no escape for a literal brace.

Naming the build context changes nothing else. The command still runs
without a shell, with the machine's own environment, and its working
directory is still a fresh empty scratch directory. Only its declared
`outputs`, read from that scratch directory, reach the build; an output
written into the build context instead is reported missing. The hook may
read the build context but must not write there. The build context is
what `docker build` sends to the daemon, so a file written there would
reach the build without passing the outputs check. This is a convention:
nothing enforces it yet (#4553).

This is the hook planned for Frinz's private catalog-contract wheel
(#4412 item 4). It cannot run yet. Three pieces are missing: the
`--repo-root` and `--output-dir` flags on Frinz's
`scripts.private_catalog_contracts` module (in the Frinz repository, not
this one), a Frinz Dockerfile that reads the
wheel from `kestrel-prebuild`, and a way for `kestrel deploy build` to
build the `frinz` image. Today it builds only `kestrel` and
`kestrel-multi_agent`.

```toml
[[build.pre_build]]
name = "catalog-contracts-wheel"
images = ["frinz"]
command = ["env", "PYTHONDONTWRITEBYTECODE=1", "PYTHONPATH={build_context}",
           "uv", "run", "--no-project", "--python", "3.11", "--",
           "python", "-m", "scripts.private_catalog_contracts", "prepare",
           "--repo-root", "{build_context}", "--output-dir", "private-wheels"]
outputs = ["private-wheels"]
```

The script reads the repository's `pyproject.toml` and `uv.lock` and
imports `scripts.*` from it, so the repository goes on `PYTHONPATH` and is
passed as `--repo-root`. `--output-dir private-wheels` is relative, so the
wheel lands in the scratch directory and reaches the build as
`private-wheels` in the `kestrel-prebuild` context. `PYTHONDONTWRITEBYTECODE=1`
keeps the read-only convention: without it, Python writes
`scripts/__pycache__` into the repository as it imports the script.

**Secrets.** A `[profiles.<name>.secrets]` entry names a secret in the
backend's own store. It never holds a value. It takes two forms:

- `ENV = "<name>"` pins the version that is current when the release is made.
- `ENV = "<name>:<version>"` pins that exact version.

The deploy resolves every entry to one version and refuses any version that
is disabled or missing. It sends only those pinned references to the
backend, and reports them as `secret_refs` (`ENV: name:version`).
`${VAR}` substitution and `:latest`/`:current` are refused by name; the
refusal never repeats the entry. A running revision keeps the version it
was deployed with, so after a rotation, redeploy to pick up the new
version.

A Cloud Run profile's optional `registry` must be a Google registry:
`gcr.io`, `<region>.gcr.io`, or `<location>-docker.pkg.dev/<project>/<repo>`.
The read-back presents a project-wide access token, so any other host is
refused before one is minted.

**What the deploying identity needs.** On Cloud Run it needs read access to
the image repository, so it can read the manifest digest, and
`secretmanager.versions.get` on every referenced secret. That permission
reads version metadata only, never a payload. The runtime service account
still needs Secret Accessor on the same secrets.

### Azure Container Apps profiles

An Azure profile names resources that are provisioned outside Kestrel.
Deploy never creates them, and refuses by name when one is unset or
missing:

| Field | What it names |
|---|---|
| `region` | The Azure region. There is no default region. |
| `registry` | The Azure Container Registry login server (`<name>.azurecr.io`, public cloud). Images push and pull here. Any other host is refused, because the push and the read-back present an Entra ID token to it. |
| `managed_identity` | The resource id of the user-assigned managed identity the app runs as. It pulls from the registry and reads the vault. |
| `job_managed_identity` | Optional resource ID of a separate user-assigned identity for this profile's migration job. If omitted, the job shares `managed_identity`. |
| `job_secret_keys` | Azure requires this array of distinct environment names from `[secrets]` for a dedicated job identity. Use `[]` for no credentials. Omit it for shared identities. |
| `key_vault_url` | The Key Vault (`https://<vault>.vault.azure.net`) holding the profile's `[secrets]`. It is required when the profile names any. |
| `managed_environment` | The resource id of the Container Apps environment (`/subscriptions/<id>/resourceGroups/<group>/providers/Microsoft.App/managedEnvironments/<name>`) the app and its jobs run in. It must be in the provider's subscription. Every deploy and release operation reads it first and refuses by name when it is missing or unreadable (#4412 L3, C2). |
| `maintenance_image` | Only for a stop-the-world release: the digest-pinned image (`<registry>/<repo>@sha256:<digest>`) that quiesce routes traffic to. It should answer every request with 503. See "Azure release operations" below. |

Build into the registry with `kestrel deploy build --tag <tag> --profile
<azure-profile>`. The push authenticates with the Entra ID token of the
signed-in Azure credential (`az login`, workload or managed identity),
exchanged for an ACR token. That token reaches `docker login` on stdin. No
registry password or admin key is read from the environment.

Secrets reach the app as Key Vault references, never as values. Each
`[secrets]` entry becomes an app secret whose `keyVaultUrl` is the pinned
version's URI, read by `managed_identity`. A bare name pins the newest
version, and is refused if that version is disabled, expired or not yet
active; it never falls back to an older one. Resolving it lists version
metadata only, and needs
permission to read secret metadata in the vault (for example, Key Vault
Reader). The managed identity needs AcrPull on the registry and Key Vault
Secrets User on the vault. Kestrel does not yet check that the identity can
read each reference before deploying. A missing grant surfaces when the
revision starts. `kestrel deploy secrets sync` refuses an Azure profile:
set vault values with Azure's own tools (`az keyvault secret set`).

### Azure release operations

`AzureContainerProvider` declares the operations a stop-the-world release
uses (#4412 L3, L5): `create_revision`, `list_revisions`, `revision_url`,
`promote`, `deactivate`, `rollback`, `quiesce`, `run_job`, `check_job`,
`job_outcome` and `find_job_executions`. Cloud Run declares none of them yet, so a
release strategy that needs them refuses a Cloud Run profile by name
before it changes anything. Each operation takes and returns exact
identities: a `RevisionId`, a `JobExecutionId`, an `ImageDigestRef`.

**What must exist first.** None of this is created or changed by Kestrel:

- The environment named by `managed_environment`.
- The container app, named by `service_name`, in that environment, with
  ingress on and in **multiple-revision mode**. A release refuses an app
  in single-revision mode and never switches it; switch it once with
  `az containerapp revision set-mode --mode multiple`. The app runs as
  `managed_identity` and pulls from `registry` as that identity. Some
  revision must hold all of its traffic by explicit weight.
- The migration job, a Container Apps job in the same environment. It is
  manually triggered, runs one task (`parallelism` 1 and replica
  completion count 1), never retries (`replicaRetryLimit` 0), and has one
  container and no init container. It runs and pulls from `registry` as
  `job_managed_identity` when set, otherwise as `managed_identity`.
  Its `replicaTimeout` is set and no
  longer than the release's job timeout. It references each selected secret
  version itself (see below).
- `maintenance_image`, pushed to `registry`, for quiesce.

`kestrel deploy <azure-profile>` replaces the whole app and would switch it
to single-revision mode, so it refuses an app in multiple-revision mode.
Once an app is released this way, release it only through the release
operations. It writes the profile's declared `probes`, and refuses
`secret_files`: only `create_revision` mounts secret files, because it
mounts the versions a release pins and records.

**Revisions.** `create_revision` creates `<app>--<suffix>` at 0% traffic.
The update it sends writes the app's current traffic split back as
explicit revision weights. It keeps the revision mode and the ingress, and
the new revision is not in the split. It reads the revision back by its
exact name, running the requested digest. A suffix that already names a
revision is refused, so one suffix is one release; `hold-*` is reserved.
Each pinned secret becomes an app secret named for its version
(`<env-name>-<version>`, for example `database-url-4387e9f3...`). It
references that Key Vault version as `managed_identity`, so an earlier
revision keeps reading the version it was created with. When a revision
adds secrets, an existing app secret that holds a value is refused: the
update sends the app's whole secret list, and Azure never returns values. `revision_url` returns the revision's own FQDN,
which answers at 0% traffic. `promote` sends 100% to one ready revision by
explicit weight, never by `latestRevision`. `deactivate` refuses a revision
that carries traffic. `rollback` sends 100% back to an exact earlier
revision, reactivating it first if needed. It refuses one that no longer
runs the recorded digest.

**Secret files.** `secret_files` maps an absolute file path to a secret in
the profile's Key Vault, written like a `[secrets]` entry: `<name>` pins
the newest version when the release is made (refused if that version is
not enabled), and `<name>:<version id>` pins that one. `create_revision` mounts each file
read-only at its path:

- The file's version becomes an app secret named for it
  (`<secret name>-<version>`). That app secret references exactly that
  Key Vault version as `managed_identity`, never the unversioned URI, so
  a release keeps the bytes it recorded (X2). An earlier revision keeps
  reading the version it mounted. A file and an env var that pin the same
  version share one app secret.
- Each directory is one `Secret` volume, `kestrel-secret-file-<hash of the
  directory>`, mounted at that directory. It lists exactly the files
  declared in it, each at its file name. Two files in the same directory
  share the volume. The mount replaces whatever the image has at that
  directory.
- A path must be absolute and normalised (no `.`, `..`, `//` or trailing
  `/`), name a file below a directory other than `/`, and hold no `:`.
  A directory inside another declared directory is refused. Each refusal
  names the path.
- `secret_file_adoptions` adopts a manual Cloud Run volume, so an Azure
  profile that sets it is refused by name.

The backend resolves nothing. The release that calls `create_revision`
must pin each `[secret_files]` entry through the profile's store, as it
pins `[secrets]` (`DeployManagerCore._resolve_secret_file_refs`), pass the
result as `secret_file_refs` (path -> `VersionedSecretRef`) beside
`secret_refs` (env var -> `VersionedSecretRef`), and record both, so the
versions it records are the versions the revision reads. No release in
core calls `create_revision` yet; the release strategies are later #4412
layers. A declared file with no pinned ref is refused before Azure is
called. As with `secret_refs`, an entry the profile does not declare is
mounted too, so a caller passes exactly what it records. A
`${VAR}` in a `[secret_files]` entry is refused, as in `[secrets]`: an
entry names a secret, never a value.

**Probes.** `[profiles.<name>.probes]` declares the app container's health
probes. It is provider-neutral. Its subtables are `startup`, `liveness`
and `readiness`, and each one declares an HTTP GET probe:

| Key | Meaning |
|---|---|
| `path` | Required. The request path, starting with `/`. |
| `port` | The container port. It defaults to the profile's `port`. The release does not compare that with the app's ingress target port, so set `port` when they differ. |
| `initial_delay_seconds`, `period_seconds`, `timeout_seconds`, `failure_threshold` | Whole numbers. Each one left out is not sent. |

**Unset means undeclared.** A kind that is left out declares no probe, so
Container Apps adds its own default probe of that kind (a TCP probe on the
ingress port). A timing that is left out takes the platform's default for
that one field. Kestrel adds no defaults of its own apart from `port`. A
key the table does not take is refused by name, as in `deploy_lock`.

`create_revision` writes the declared probes on the new revision's
container as HTTP GET probes (scheme `HTTP`), with the timings as declared.
Before Azure is called, each timing must be in the range Container Apps
accepts: `initial_delay_seconds` 1-60, `period_seconds` 1-240,
`timeout_seconds` 1-240, `failure_threshold` 1-240. For
`failure_threshold`, the REST spec's text says 1-10, but the platform's
own default probes use 240 (startup) and 48 (readiness), and Microsoft
reports both accepted (microsoft/azure-container-apps#1100). So Kestrel
bounds it at 240. A lower limit that Container Apps enforces for one probe
type refuses the write (`ContainerAppProbeFailureThresholdOutOfRange`),
and `create_revision` reads the revision back as not created, with
Azure's error. Cloud Run refuses a profile that declares `probes`, until
#4535: it keeps the service's own probes (see below).

The holding revision quiesce creates mounts no file and declares no probe.
The update that creates it sends an empty volume list, because the update
is a merge patch and would otherwise keep the previous revision's volumes.

A Frinz-shaped profile, with its sovereign trust root read from Key Vault
as a file and up to 10 minutes for startup:

```toml
[profiles.frinz-prod.env_vars]
KESTREL_SOVEREIGN_TRUST_ROOT_PATH = "/var/run/frinz-governance/sovereign-root.did.json"

[profiles.frinz-prod.secret_files]
# A Key Vault secret name in key_vault_url, pinned when the release is made.
"/var/run/frinz-governance/sovereign-root.did.json" = "frinz-sovereign-root"

[profiles.frinz-prod.probes.startup]
path = "/live"
period_seconds = 10
timeout_seconds = 5
failure_threshold = 60

[profiles.frinz-prod.probes.liveness]
path = "/live"
initial_delay_seconds = 45
period_seconds = 30
timeout_seconds = 5
failure_threshold = 3
```

Container Apps shows an update's requested configuration while the update
runs (`provisioningState` `InProgress`), and still shows it after a failed
update. So a configured split proves nothing on its own:

- Nothing is written to an app whose last operation has not finished.
  The release refuses by name and writes nothing, because a write sent
  then would be refused or queued behind one whose outcome is unknown.
- A write is done only when the app reads `Succeeded` and the split
  reads back as requested twice: as configured, by explicit revision
  weights, and as each revision's effective weight.

A write whose outcome is unknown is read back and never re-issued. That
covers a write that failed, lost its answer, or was still running after
600 s. A write still running is named in the error as one that may yet
apply.

**Quiesce.** Container Apps sends 100% of an app's traffic to its active
revisions while ingress is on, and will not deactivate a revision that
carries traffic. So quiesce works in three steps:

1. Ready a holding revision. This is
   `<app>--hold-<first 12 hex of the digest>` of `maintenance_image`,
   with 0 to 1 replicas. It is created at 0% if absent and reactivated if
   inactive. Then quiesce waits until it reads ready: active, provisioned,
   running and not unhealthy. One that never gets ready gets no traffic.
2. Route all traffic to the holding revision.
3. Deactivate every other active revision.
4. Return once a listing reads back **drained**: every revision except the
   holding one is inactive, reports zero replicas and carries no traffic,
   and the holding revision is ready with 100%. A replica count Azure does
   not report is not zero.

Both waits share `drain_timeout`. A quiesce that fails after reading the
split raises `QuiesceError`, which carries that split (`prior_traffic`) and
the holding revision. Traffic may have moved before the failure. The record
of a successful quiesce holds the same prior split, application revisions
only. A `rollback` to a revision in it reverses the quiesce. The holding
revision then stays active at 0% and scales to zero.

Running quiesce again resumes where it stopped. A rerun finds the traffic
already on the holding revision, so its record's `prior_traffic` is empty.
The split to restore is in the first attempt's `QuiesceError`, or in the
caller's own snapshot taken before quiescing.

**First install.** Every container app has at least one revision, so
`list_revisions` never reads empty on Azure. The infrastructure that
creates the app can create it with only its holding revision. A listing
with no application revision (every `Revision.holding` true) is then the
first-install case.

**Which revision is holding** (rv-4412-L5 condition 2, #4557). A revision
is holding only when its name is exactly the one quiesce gives the
profile's `maintenance_image` and it runs exactly that image. The name
alone proves nothing: `create_revision` refuses `hold-*` suffixes, but a
revision made in the portal or with `az` can take one. So:

- A revision with the holding revision's name that runs any other image
  (or no digest-pinned one) is refused as inconsistent wherever the app is
  listed, quiesced or released.
- Any other `hold-*` revision, made by hand or by quiesce for an earlier
  `maintenance_image`, is not holding. While it carries no traffic it
  lists as an application revision, so the app is never a first install.
  While it carries traffic it is refused: a release could neither tell
  what it serves nor roll back to it. Move its traffic, or set
  `maintenance_image` back to the image it runs.
- A profile that sets no `maintenance_image` has no holding revision.

Revisions cannot be deleted in Container Apps, so changing
`maintenance_image` leaves the earlier holding revision listed. While it
still serves (an app never released since, or left held), releases are
refused as above, so change `maintenance_image` only while an application
revision serves. Once it is inactive, quiesce treats it like any other
revision. On an app never released, it also means the app is no longer a
first install: the next release is an upgrade from held, which refuses
`database = none:first_install` and never runs the first-install migrate.
A revision with the holding revision's name on another image can only be
left behind: deactivate it and use a `maintenance_image` with another
digest.

**Jobs.** `check_job` makes every check `run_job` makes before its intent
(the job, the image, the pinned secrets, the timeout) and nothing else: no
intent, no submit. A release calls it while the app still serves, so a job
that would be refused is refused before anything is quiesced; `run_job`
checks again. `run_job` reads and checks the job, then records the submit
intent (release id and job) through the caller's `SubmitIntentRecorder`.
If recording raises, nothing is submitted. Then it starts the job once.
The execution carries the release id as the environment variable
`KESTREL_RELEASE_ID`. A start whose outcome is unknown is never retried:
it raises `JobSubmitError` at `AT_OR_AFTER_SUBMIT`.
`find_job_executions(job, release_id)` lists the job's executions and
returns those carrying that release id. A listing it cannot read raises,
so an empty result means that no listed execution carries the id. Azure
keeps a bounded execution history, so an empty result never proves that
nothing was submitted.

The execution template replaces the job's container settings. The
execution runs exactly the release image, the given command, the given
environment, the selected pinned secrets and the release id.

The job's secrets are **verified, never updated**. Every selected version
must already be a job secret referencing that exact Key Vault version as
the job identity. Updating the job would rewrite every secret it holds,
and the read model carries no value to send back for a secret that holds
one. After a rotation, reference the new version on the job
(`az containerapp job secret set`) before releasing.

**Dedicated job identity.** Set `job_managed_identity` and
`job_secret_keys = ["DATABASE_URL", "DB_PASSWORD"]` next to
`managed_identity` for a migration that needs those two variables.
Grant the job identity registry pull and read access to just those
Key Vault secrets. Keep all app-only grants off that identity.
Selection uses environment names, even when two names share a version.
Before quiescing and again before submission, Kestrel checks the job's
principal against the identity resource, requires a single registry using
that identity, and verifies one named job secret per distinct selected Key
Vault version. Extra credentials or identities stop the release. The
release notes record the checked job identity. Each release profile can
name a separate migration identity.

`job_outcome` reads the execution by its exact id. Succeeded, Failed and
Stopped (`CANCELLED`) are terminal, and Running and Processing are
`RUNNING`. Anything else, including an execution Azure does not find, is
`UNKNOWN`, which is not success. A read that fails raises.

The job's `replicaTimeout` is the server-side limit: Container Apps stops
the replica, and the execution reads Failed. The release's own wait on
`job_outcome` is the caller's limit. `run_job` refuses a job whose
`replicaTimeout` is unset or longer than the timeout it is given.

**Grants not yet checked.** Kestrel does not check that either identity
can read each Key Vault reference before it creates a revision or starts a
job (#4506). A missing grant surfaces when the revision or the execution
starts.

The durable single-agent production profile explicitly selects
`KESTREL_A2A_PEER_POLICY=isolated`: its signed native discovery card is published,
but no inbound sender or outbound peer is trusted. This is not a privacy mode
or a replacement identity. It keeps the original runtime, database custody,
native authorization checks and readiness gate. Missing peer configuration
does **not** select isolation automatically. Combining this policy with an
injected directory/resolver, a discovered host directory, `KESTREL_HOST_URL`,
any `KESTREL_A2A_PEER_IDENTITY_*` setting or `KESTREL_A2A_FEDERATED_DID` refuses
startup, even when a conflicting setting is empty or false. Fleet and tenant
embeddings must retain their own explicit scoped peer policy instead.
Standalone policy installation belongs to the canonical
`prepare_single_agent_native_publication` factory, not only the HTTP server
wrapper. Direct library embeddings obey the same isolation/conflict contract.

A profile deploy succeeds only when the new revision passes the post-deploy
readiness gate (`GET <service_url>` + `[manager].health_check_path` returning
2xx/3xx within `health_check_timeout_seconds`, and not reporting
`agent_initialized: false`). The result reports the two stages separately:
`control_plane_status` (`succeeded`, `failed`, `not_started`) says whether the
provider created the revision; `readiness_status` (`ready`, `unready`,
`unknown`) says whether it serves. A created but unready revision exits 1,
names the revision, URL, and failed gate, and is left in place for
inspection — nothing is rolled back automatically. `unknown` means no probe
could run (for example, the provider returned no URL) and is also a failure.

An update preserves the fetched service's traffic, database attachments,
service account and other unmanaged settings, but clears its previous revision
name. Cloud Run generates a new revision identity rather than attempting to
change an existing immutable revision. Existing explicit traffic allocations
remain explicit; this does not switch traffic to the latest revision. When
staging at zero traffic, validate the new revision's tagged URL and original
identity before deliberately changing the serving allocation.

Preservation includes the existing container's volume mounts, startup/liveness/
readiness probes, command/arguments, name, ingress protocol and unmanaged resource limits
and flags. A Cloud Run deploy keeps the service's own probes and writes none
from the profile, so a profile that declares `[probes]` is refused by name
before anything is read or sent, rather than ignored. Writing declared probes
on Cloud Run is the follow-up, #4535. A database volume definition without its `/cloudsql` container mount
does not provide a usable socket. The profile changes only its managed image,
environment, ingress port, CPU/memory limits and template scaling/timeouts.
An existing multi-container service or conflicting explicit probe port is
refused before dispatch; reconcile that configuration explicitly. Hosted unit
tests retain the `cloud` extra so provider regressions execute instead of
silently skipping their entire module.

The `cloud` extra requires `google-cloud-run>=0.15.0`, whose container message
includes readiness probes. Older SDKs cannot preserve and validate that field;
the declared minimum and resolved lock must agree with the provider contract.

## GitHub deployment identity

The deployment workflow uses the shared `.github/actions/gcp-deploy-auth`
composite action with GitHub OIDC and Google Workload Identity Federation.
Set the repository variables `GCP_WIF_PROVIDER` (the full provider resource
name) and `GCP_DEPLOY_SERVICE_ACCOUNT` (the deployment account email).
The workflow passes its configured `PROJECT_ID` to the action and exports
`GCP_PROJECT_ID` for the deployment CLI. Missing or empty identity configuration
stops the job before authentication; there is no service-account JSON key
authentication path.

The local action is loaded from the checked-out deployment ref. Deploy current
main or a release that includes that action; older tags without it cannot be
redeployed through this workflow. This prevents returning to the old key-based
authentication path.

The provider must restrict GitHub's issuer to this repository and owner using
the immutable `repository_id` and `repository_owner_id` claims, and to the
`deploy.yml` workflow on the intended main/tag refs. Grant that restricted
principal `roles/iam.workloadIdentityUser` on the deployment service account.
Do not broaden another repository's existing provider. See Google's
[deployment pipeline federation guide](https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines).

The authentication action still writes a temporary `gha-creds-*.json`
federation configuration in the checkout for gcloud and Docker credential
refresh. Rollout requires the root and nested credential exclusions in
[PR #3929](https://github.com/KestrelSovereignAI/kestrel-sovereign/pull/3929)
first; short-lived credentials must not enter an image either. Verify a real OIDC
build/deployment before removing the old repository key secret. Retire an old
key only after identifying and migrating its other consumers; a key embedded
in a historical image remains usable until disabled or deleted.

## Environment variables

The CLI reads from your shell env (or `.env` if you `set -a && source .env`).
Required:

- `GCP_PROJECT_ID` — e.g. `kestel-469222` (also reads `[manager].gcp_project_id` in `deploy_config.toml`)
- `KESTREL_ALLOWED_EMAILS` — comma-separated list of authorized Google accounts; expanded into `[profiles.*.env_vars]` via `${KESTREL_ALLOWED_EMAILS}` placeholders.
- A git credential that can read `kestrel-feature-github-app` (build only, for the `github-app-wheel` pre-build hook): for example `gh auth setup-git`, or the `insteadOf` rewrite `deploy.yml` configures. It stays on the build machine and never enters the image.

Production also requires `KESTREL_PROD_EXPECTED_DID`. It is the exact active
signing DID provisioned during the custody ceremony below; the deploy manager
rejects an unset, unresolved, or non-DID value.

## Cloud Run identity and state lifetime

Cloud Run's writable filesystem is in-memory and disposable: files written by
one instance do not survive that instance and are not shared with another
instance. Kestrel profiles therefore declare one of two explicit contracts:

| Mode | Allowed use | Identity and state |
|---|---|---|
| `ephemeral_demo` | Development/test only, exactly one maximum instance | May mint a new test/demo DID after a cold start; SQLite and memory are intentionally disposable |
| `durable_sovereign` | Single-agent production | Restores one encrypted, pinned identity bundle; PostgreSQL is the authoritative store for DID, constitution anchor, audit records, and memory |

The checked-in `dev` and `multi-agent-dev` profiles are explicit ephemeral
demos and cap `max_instances` at 1. They are not sovereign production
deployments. `prod` is durable and *may* scale horizontally, because every
instance restores the same cryptographically verified signing identity and uses
the same transactional PostgreSQL database. `multi-agent-prod` is intentionally
refused until Kestrel can bind a separate custody bundle and database identity
to every hosted agent.

The checked-in `prod` profile nonetheless caps `max_instances` at 1, because the
contract permitting horizontal scale is not the same thing as a substrate able
to serve it. Each instance opens up to 10 pooled plus 4 advisory runtime
PostgreSQL connections, plus the one connection that renews the durable signal
owner (#4001), plus Hold's one-connection operational pool and
separately bounded one-connection advisory pool on the primary database, plus
the Distributed Stop store's one connection and its owner heartbeat's own
connection.
Hold's independent evidence database has the same operational-plus-advisory
pair. The cap must therefore be raised together with the database tier (or a
connection
pooler added) rather than on its own — see the comment above `[profiles.prod]`
in `deploy_config.toml`. A profile that advertises capacity its database cannot
supply is a declaration nothing has provisioned.

Do not put SQLite on a Cloud Storage mount. Object storage does not provide the
filesystem locking/transaction semantics SQLite requires. See Google's
[Cloud Run runtime contract](https://docs.cloud.google.com/run/docs/container-contract),
[Cloud Run limits](https://docs.cloud.google.com/run/quotas), and
[Secret Manager integration](https://docs.cloud.google.com/run/docs/configuring/services/secrets).

### Production custody ceremony

Perform this from an isolated operator host against a new, dedicated
PostgreSQL database. Keep the output directory and bundle outside the source
tree. The same `KESTREL_DATA_KEY` must protect the identity at ceremony and at
runtime.

Before using the runtime URLs, connect to each database as its owner or a
PostgreSQL administrator and grant the role named by that URL only the probe
Kestrel uses to prove that the two databases live on different clusters.
Replace `kestrel_runtime` with that URL's role; repeat this in the other database
and for its role when the two URLs use different roles.

```sql
GRANT EXECUTE ON FUNCTION pg_catalog.pg_control_system()
  TO kestrel_runtime;
```

```bash
export KESTREL_DATABASE_URL='postgresql://...'
export KESTREL_HOLD_EVIDENCE_DATABASE_URL='postgresql://...'
export KESTREL_DATA_KEY='...'
export KESTREL_DID_WEB_DOMAIN='agents.kestrelsovereign.com'
export KESTREL_CEREMONY_DIR="$(mktemp -d)"

uv run python - <<'PY'
import asyncio
import os

from kestrel_sovereign.inception_service import create_kestrel_identity_async
from kestrel_sovereign.hold import HoldStore
from kestrel_sovereign.hold.state import (
    commit_postgres_hold_pair_custody,
    initialize_postgres_hold_databases,
)
from kestrel_sovereign.storage.async_database import AsyncDatabase

async def provision():
    db = await AsyncDatabase.postgres(os.environ["KESTREL_DATABASE_URL"])
    try:
        credentials = await create_kestrel_identity_async(
            output_dir=os.environ["KESTREL_CEREMONY_DIR"],
            database=db,
            agent_name="Kestrel Production",
            did_web_slug="kestrel",
        )
        print(credentials.agent_did)
    finally:
        await db.close()

    hold_db, evidence_db, pair_id = await initialize_postgres_hold_databases(
        os.environ["KESTREL_DATABASE_URL"],
        os.environ["KESTREL_HOLD_EVIDENCE_DATABASE_URL"],
        control_db_path=os.path.join(
            os.environ["KESTREL_CEREMONY_DIR"], "host-features.db"
        ),
    )
    try:
        hold = HoldStore(
            hold_db,
            evidence_db=evidence_db,
            expected_postgres_pair_id=pair_id,
        )
        await hold.ensure_schema()
        commit_postgres_hold_pair_custody(
            os.path.join(
                os.environ["KESTREL_CEREMONY_DIR"], "host-features.db"
            ),
            pair_id,
        )
        print(f"KESTREL_HOLD_PAIR_ID={pair_id}")
    finally:
        await hold_db.close()
        await evidence_db.close()

asyncio.run(provision())
PY

# Set this to the DID printed above. The bundle command verifies the encrypted
# private keys against that DID before exporting anything.
export KESTREL_PROD_EXPECTED_DID='did:web:agents.kestrelsovereign.com:kestrel'
# Set this to the canonical UUID printed as KESTREL_HOLD_PAIR_ID above.
export KESTREL_HOLD_PAIR_ID='00000000-0000-0000-0000-000000000000'
uv run python -m kestrel_sovereign.identity.custody_bundle create \
  --agent-dir "$KESTREL_CEREMONY_DIR" \
  --expected-did "$KESTREL_PROD_EXPECTED_DID" \
  --output "$KESTREL_CEREMONY_DIR/custody.json"
```

The Hold evidence URL must name a database on a different PostgreSQL
cluster/Cloud SQL instance in an independent backup/restore domain. Another
database or schema on the primary cluster is refused because one cluster-level
restore would roll both back together. Its history head and pending-publication
journal are deliberately excluded from restores of `KESTREL_DATABASE_URL`, so
rolling the primary database back cannot silently erase a later Hold. Kestrel
also binds both databases to their original primary/evidence roles; swapping
the two URLs fails closed rather than bootstrapping empty state.

Run the `GRANT EXECUTE` above in both databases for both PostgreSQL runtime roles
before the first boot. PostgreSQL restricts `pg_control_system()` to superusers
and `pg_monitor` by default, but permits granting this one function directly;
the narrow function grant is sufficient, so do not grant the broader
`pg_monitor` role. The function reports cluster-wide control data, including the
`system_identifier` Kestrel compares. See PostgreSQL's
[control-data function](https://www.postgresql.org/docs/current/functions-info.html#FUNCTIONS-INFO-CONTROL-DATA)
and [function privilege](https://www.postgresql.org/docs/current/ddl-priv.html)
documentation.

Run `uv run kestrel doctor` (or `uv run kestrel setup --check`) from the
deployment environment before boot. Readiness now connects to both URLs,
executes the control-data probe with each runtime role, and refuses two URLs
whose `system_identifier` values place them on the same PostgreSQL cluster.

Upload both database URLs, the data key, and `custody.json` as separate Secret
Manager secrets. Grant the Cloud Run runtime service account
`roles/secretmanager.secretAccessor` only on those required secrets. Secret
Manager access is visible in Cloud Audit Logs; never print the bundle/data key
or bake either into an image. Upload the exact `KESTREL_HOLD_PAIR_ID` UUID as
its own secret as well. Unlike the encrypted credentials it need not be
confidential, but its immutability is load-bearing: Cloud Run's local pair
marker disappears at cold start, and the pinned UUID is what prevents two
fresh databases from being accepted as a new Hold installation. The five
custody references in
`deploy_config.toml` must use immutable numeric versions such as `:7`, never
`:latest`: two instances in one revision must not resolve different keys or
bundles. Cloud Run environment values have a 32 KiB limit, which the bundle
export enforces.

After adding a new secret version, update all five numeric references and
deploy a new immutable image tag. A revision whose database, data key, bundle,
pair UUID, or expected DID is missing/mismatched fails startup and never
re-incepts. Provisioning the pair is part of the ceremony above; a durable
Cloud Run runtime will not initialize two databases that lack its externally
committed pair UUID.

### Continuity and recovery check

Before shifting traffic, record the DID, both active verification methods,
the PostgreSQL agent node's `constitution_hash`, and a non-sensitive sentinel
memory. Then:

1. Start more than one instance and send concurrent requests.
2. Roll a new revision and allow the old instances to terminate.
3. Confirm every response uses the recorded DID and verification methods.
4. Confirm the constitution hash and sentinel memory are unchanged.
5. Remove custody access from a canary revision and confirm that revision
   fails readiness instead of minting a replacement DID.

Recovery means restoring the exact pinned database, identity bundle, and data
key versions, then redeploying with the recorded expected DID. If any one of
those artifacts is unavailable, stop: creating a new identity is replacement,
not recovery.

The Cloud Run prod profile also pins the governing Constitution, signed source
descriptor, Sovereign public root, and audit credential. Use
`secret_file_adoptions` to map each absolute file path to its existing manual
volume name during the first managed rollout. The deployer adopts a single
unaliased directory mount only when the Secret Manager name, pinned version,
and exact filename already match `secret_files`. It carries the file modes
forward and manages subsequent changes by the canonical volume name.

### Scheduler protocol-v2 upgrade (SQLite and PostgreSQL)

Do not use ordinary rolling overlap when upgrading a database that has ever
been served by the legacy scheduler. The legacy poller cannot see a v2 claim
lease and can execute an occurrence it read before the claim update. This is a
deliberate quiesced rollout, not an advisory compatibility mode. It applies to
both local SQLite and shared PostgreSQL: SQLite requires stopping every process
with that database open (normally one local host); PostgreSQL requires stopping
every replica and every host that can write schedules.

Real SQLite and PostgreSQL scheduler leases use database time, not the host
clock. That protects normal claim/renew/final-CAS timing from host skew, but it
does **not** make an old binary compatible: only the quiesced cutover below
prevents an old selector from dispatching an occurrence it observed before the
v2 fence.

#### Preflight and backup

First identify the actual scheduler database from the service environment:

```bash
printf 'backend=%s\n' "${KESTREL_DB_BACKEND:-sqlite}"
test -n "${KESTREL_DATABASE_URL:-}" && echo 'PostgreSQL URL is configured'
printf 'SQLite directory=%s\n' "${KESTREL_DB_PATH:-$PWD}"
```

Inventory all old images/processes that use that database, including API or
worker processes that can add, resume, update, or enable schedules. Stop them,
remove their auto-restart path, and wait for their in-flight dispatches to
finish before beginning the fence. Take a restorable backup *while they are
stopped*:

```bash
# PostgreSQL: keep the dump outside the deployment host and restrict its mode.
umask 077
pg_dump --format=custom --file="./kestrel-pre-scheduler-v2.dump" "$KESTREL_DATABASE_URL"

# SQLite: point this at the actual existing agent database.  sqlite3's backup
# command captures a consistent database, including WAL-backed state.
export KESTREL_SQLITE_DB="${KESTREL_DB_PATH:-$PWD}/kestrel_prime.db"
sqlite3 "$KESTREL_SQLITE_DB" ".backup './kestrel-pre-scheduler-v2.db'"
```

For a multi-agent SQLite host, repeat the SQLite backup for each existing
`agent_data/<agent>/kestrel_prime.db`. Do not copy only the main `.db` file
while a process is running; its `-wal` contents may hold committed state.

#### Fresh v2 fleets and newly added DIDs

The shared PostgreSQL host performs a non-polling protocol preflight before
parallel agent initialization. It uses a database-global provenance marker and
PostgreSQL transaction advisory lock, then seeds rollout state for every
configured, resolvable local DID. This prevents the first fresh v2 DID from
making a second fresh DID appear to be a legacy upgrade merely because the
shared table now exists.

Do not manually insert those rows. A new DID added to a fleet whose durable
global provenance is already `fresh-v2` is seeded active by normal startup. If
the provenance marker is absent, unknown, or records a legacy table, the table
is treated as a migration even when it is empty and the acknowledgement process
below is required. A configured cold DID whose identity cannot be resolved
read-only is omitted from scheduler authority; the healthy fleet remains up,
but readiness reports a sanitized scheduler-identity failure until the
configuration/identity is repaired.

#### Controlled cutover

Use the appropriate stop/upgrade path, but keep the same ordering on every
backend:

```bash
# Local checkout: stop the old server before asking the new CLI to restart it.
kestrel terminate
kestrel update

# systemd: repeat for every unit/replica that uses the database.
sudo systemctl stop kestrel.service
sudo systemctl reset-failed kestrel.service

# PyPI deployment: pin the exact vetted v2 release; do not use an unbounded
# --upgrade during this compatibility transition. Run this with the same
# interpreter/venv used by the service, before starting its unit again.
export KESTREL_V2_VERSION='<selected-v2-release>'
python -m pip install --upgrade "kestrel-sovereign==${KESTREL_V2_VERSION}"

# Start a systemd service only after its selected v2 artifact is installed.
sudo systemctl start kestrel.service
```

1. Start one v2 candidate **without** `KESTREL_SCHEDULER_ROLLOUT_ACK`. If the
   database has no durable `fresh-v2` provenance and has an existing
   `scheduled_tasks` table (including an empty one), startup leaves affected
   agents quiesced and logs the durable activation nonce. Treat this as expected
   controlled non-readiness, not a canary that may serve traffic.
2. Recheck that no legacy process can poll or write. Set
   `KESTREL_SCHEDULER_ROLLOUT_ACK=<logged-nonce>` only on the v2 candidate and
   start it again. For multiple independently quiesced agents, supply a
   comma-separated nonce list. For example, set the variable in the systemd
   unit/drop-in or deployment revision, then restart that v2 process.
3. If v2 reports a replacement nonce, a row changed after fencing; return to
   step 1. Do not reuse the old acknowledgement. Once activation succeeds,
   remove the acknowledgement from later steady-state revisions, confirm
   readiness, and only then scale v2 replicas and schedule writers normally.

The durable control row is per agent DID and activation uses a database CAS.
Rows that arrive **or change** after the fence invalidate the nonce rather than
being adopted by the acknowledgement, so no operator SQL workaround is safe.

The fence also includes already-claimed rows, which legacy selectors do not see
as enabled work. Before an effect is dispatched, v2 serializes admission with
the DID's active rollout state and rechecks its exact database-time lease. If
fencing wins, the effect does not start; its execution identity remains as a
v2 recovery occurrence after activation. If dispatch wins, fencing waits for
that execution's terminal CAS. Never attempt to repair this race by clearing a
claim token, changing `enabled`, or editing scheduler control columns by hand.

Some pre-fence rows deliberately remain paused after a successful
acknowledgement. The legacy order is: select an enabled overdue row, dispatch
it, then re-read `enabled` before rescheduling. A fence between those steps can
leave an externally executed occurrence with its old `next_run_at` still
overdue. V2 marks that ambiguous row
`rollout_ambiguous_legacy_occurrence` and leaves it disabled. Reconcile the
external effect, then use the supported schedule resume operation deliberately;
do not re-enable it with SQL. A true pause requested while quiescing is also
preserved rather than being restored by activation.

#### Failure and rollback rule

After any v2 process has fenced a legacy table, the database is **forward-only**
for normal recovery: do not put an old scheduler binary back into service. An
old binary can leave fenced schedules dormant or interpret only the
legacy-visible columns. Fix the v2 deployment and complete its acknowledgement
instead. Never manually clear fence/control columns or re-enable rows with SQL.

The only rollback is a full, deliberate restore of the pre-cutover backup while
**all** scheduler pollers and schedule writers remain stopped, followed by a
deployment of the old version against that restored database. PostgreSQL
operators should use their database team's verified restore/PITR procedure;
SQLite operators should restore the verified `.backup` artifact as an offline
database replacement. That rollback discards every database change after the
backup, so record the decision and validate identity/constitution continuity
before reopening traffic. A failed v2 canary is therefore not a reason to
restart a legacy image against the fenced live database.

### Distributed Stop owner lease upgrade (#4280)

The release that moves the Stop owner lease into `stop_owner_leases` changes
how one host decides another's owner is dead. Crossing it, on SQLite or
PostgreSQL, is all at once:

- no traffic split between a revision before #4280 and one after it;
- no rollback across it while turns are in flight;
- the old revision is **unreachable**, not only unsplit: a Cloud Run revision
  tag, or any route that still reaches an old instance, keeps it able to
  receive a Stop.

New code judges an owner that has no lease row (one from before #4280) by the
old rule: its generation is retired once the `heartbeat_at` that owner keeps
renewing is a lease old. Old code cannot be changed, and it judges every owner
by `heartbeat_at`, which new code writes once, at registration. **The accepted
cost:** while an instance from before #4280 still handles Stop requests and an
owner from after it has work, a Stop that old instance handles retires the
generations it names once they are a lease old. That owner then fences with
`durable generation was lost`, and **the fence takes the whole owner: every
in-flight turn of every agent it hosts**. The named turn does stop. The old
instance's wait returns `unreachable` unless the fenced owner settles the
generation inside the wait; do not expect `stopped`.

There is no fence against reapers from before #4280: dropping or renaming
`heartbeat_at` would break every older `register()`, so a rollback would boot a
host that admits nothing.

**This release needs the host's CPU allocated between requests** (#4299). The
heartbeat judges its lease by `time.monotonic()`, which keeps counting while a
process gets no CPU: Cloud Run with CPU allocated only during requests,
`docker pause`, SIGSTOP. A heartbeat thread that resumes a lease or more after
its identity's last accepted renewal finds that identity lapsed, so on such a
deployment every idle gap of a lease (2.0 s) or more fences the idle owner and
re-establishes it under a new identity, and the first turn after the gap may
be refused. Do not cross this release on a deployment whose CPU is withheld
between requests until #4299 is decided. A host whose heartbeat thread keeps
running between requests is unaffected.

### Windows scheduler time zones

The base package installs `tzdata` on Windows because Windows does not provide
the IANA zoneinfo database. No optional Pandas or Phoenix extra is required for
default `UTC` or named-IANA scheduler cron expressions. Use the normal base
install (`uv sync` or `pip install kestrel-sovereign`); do not solve a missing
timezone by adding an unrelated optional feature extra.

Durable isolated scheduler execution and private host ingress also require
`kestrel-sovereign-sdk[tracing]>=0.37.0,<0.38`. Before releasing Core, publish
and test compatible constraints in Frinz and the observability fleet; Core does
not relax this safety floor for an older downstream resolver. The Core
dependency-contract test checks the Core base/observability declarations and
lockfile only, so downstream release verification remains an explicit release
gate.

### Agent database size, retention and backups

Most of a large agent database is operational telemetry, not memory. Before
#3785 four tables had no effective retention: `health_log` (one liveness
result a minute, ~860 MB per agent), `task_execution_log` (every scheduled
run, including the every-minute no-op ticks), `signal_log` (rows carried a
per-source expiry, but nothing removed them) and `restart_status_events`.
The `trash_retention` maintenance cron, every 6 hours, now removes their
expired rows: up to `max_rows_per_sweep` per table per run, in small batches.
The windows are `[telemetry_retention]` in `kestrel.toml`; see
`kestrel.toml.example`. The cron's result in `!schedule history` reports each
table's `rows_purged`, and `capped: true` while a backlog remains.

`!health` includes a `database_size` check, so an agent can see its own
database grow: the file size, the free pages only `VACUUM` returns to the
filesystem, and the write-ahead log. It reports and never fails the probe.

Removing rows does not shrink a SQLite file: freed pages are reused by later
writes, so the file stops growing. To return the space once the cron reports
no table `capped`, stop the host and vacuum each agent database. `VACUUM`
needs about as much free disk as the database it rewrites.

```bash
kestrel terminate
sqlite3 agent_data/<agent>/kestrel_prime.db "PRAGMA wal_checkpoint(TRUNCATE); VACUUM;"
kestrel start
```

On PostgreSQL, autovacuum makes the freed rows reusable; `VACUUM FULL`
returns the space but locks each table it rewrites.

When a host runs an agent on the second edition, Kestrel uses the GitHub CLI
to verify the publisher's attestation against the trust root packaged with
the release. The stock agent images include the verifier. For a source or
wheel installation, install the [GitHub CLI](https://cli.github.com/) on the
agent service's `PATH`. Verification runs offline and requires no GitHub login.

`kestrel constitution reanchor --force` copies a SQLite agent database before
it writes. The copy goes under the backup root, `KESTREL_BACKUP_DIR` (read from
the project `.env` or the environment; relative to the project directory), or
`<project>/backups` when that is unset:

```text
<backup root>/<YYYY-MM-DD>-reanchor/<agent data dir>/kestrel_prime.db.backup-<YYYYmmdd-HHMMSS>
```

Before #3785 the copies were written beside the database, and nothing moved
them. The copy is written as `kestrel_prime.db.partial-backup-<random>` in its
final directory, flushed to disk, and only then given its final name, which is
never overwritten; a copy that fails part-way leaves nothing under that name,
and the reanchor refuses before writing anything. The backup root is created
when missing, but never its parent, so a root on an unmounted volume is refused
rather than recreated on the boot disk. Kestrel never deletes a copy: which
ones to keep is the Sovereign's decision.

### Updating checkout doctrine for an existing agent

The source-checkout doctrine bundle includes the root `AGENTS.md`, the
archived first-edition Constitution, the Tortoise Doctrine, and the agent's
loaded bootstrap sections. A checkout update that changes one of these can
make full-doctrine signals fail with `doctrine_bundle_drift` until the
Sovereign ratifies the new bundle. `kestrel constitution reanchor` changes a
different anchor and does not repair this condition.

Before changing the checkout, confirm each affected agent is in NORMAL privacy mode.
EPHEMERAL, ISOLATED, and DEIDENTIFIED modes refuse the persistent ratification
receipt; a preview in those modes does not mean the write is permitted. Use the
existing privacy transition flow to return to NORMAL if appropriate, or defer
the update. If the checkout was already updated while ratification is blocked,
restore the prior checkout bytes, fully restart the serving host, and verify
the original anchor.

Take a recoverable database backup for every affected agent, update the
checkout, then **fully restart the serving host process**. Python module
changes, including the first deployment of `!reanchor-doctrine`, require a
host process restart; `kestrel restart <name>` alone does not reload the code
of an in-process multi-agent host and can start a separate standalone server.
The host restart loads new bootstrap files and rendered sections before a
candidate hash is measured.

New doctrine receipts record the checkout root and which files were defaults,
extras, or bootstrap inputs. Older receipts can be ambiguous when they lack
that source metadata, especially when `AGENTS.md` is a bare relative name.
The command refuses to ratify an ambiguous missing input;
an operator must establish the original source from backups or audit evidence
and migrate the receipt metadata before retrying. A matching hash alone does
not establish that source.

Then, for each agent in a multi-agent home:

1. In that agent's chat, authenticated as the Sovereign, send
   `!reanchor-doctrine` with no argument. This recovery command works even
   when normal cognition is restricted. It reports whether the existing
   receipt still verifies, the literal candidate hash from the agent's loaded
   inputs, the source confirmation token, contributing files, and the effective
   bootstrap source paths and their resolved targets, plus resolved checkout
   targets, without writing.
   A historical receipt may
   verify even when the literal candidate differs. If the replacement candidate
   is ineligible, the preview still reports whether the existing receipt verifies.
2. Review the changed doctrine and bootstrap inputs. To authorize those exact
   bytes and source paths, send
   `!reanchor-doctrine <64-character candidate hash> <source confirmation token>`
   through the same Sovereign-authenticated route. If paths change after the
   preview, request a fresh token. A missing or unreadable checkout
   doctrine file, a missing previously anchored extra or still-configured
   bootstrap input,
   failed bootstrap configuration or canonical SOUL loading, invalid UTF-8,
   a bootstrap order change that was not persisted for restart, or cached
   bootstrap text that differs from a fresh durable load, or a decision index
   whose canonical `STRATEGY.yaml` changed after loading or whose projection
   did not complete,
   or a `SOUL.md` disk seed still awaiting canonical promotion,
   a navigation page
   in the archived Constitution slot, a missing existing anchor or its prior
   contributing-file list, a different
   hash, or a failed compare-and-swap refuses the write. Repair a failed
   bootstrap load and reload it before requesting a new candidate. A custom
   bootstrap input intentionally removed from persistent configuration may
   leave the receipt after its absence is confirmed by a fresh load.
   Two contributing doctrine files with the same prompt-injection basename,
   or a checkout extra that shadows a loaded bootstrap file, also refuse
   ratification; rename or remove the conflicting extra. A moved
   extra or bootstrap input with the same basename and bytes can keep the
   same hash, but the command still writes the newly authorized source paths
   into the receipt.
3. Send `!reanchor-doctrine` again: anchored and candidate hashes must match.
   Check the next full-doctrine signal for success and the host log for any
   new `doctrine_bundle_drift`. Repeat for every agent; one agent's receipt
   does not update another's.

The ratification records the previous and new hashes plus authorization on
the agent identity node, preserving each superseded anchor's file list and
timestamp alongside its receipt in history.
If verification after a write fails, the command
reports that the anchor changed but does not claim success. Restore the
intended checkout bytes and inspect a new candidate before any further
ratification. The command uses the running agent's bootstrap cache, including
rendered sections. The candidate measurement and the recheck under the
receipt-write locks read each checkout doctrine file, configured extra and
`SOUL.md` seed as a regular file without waiting: a FIFO or other special file
is refused, and the locks are released. The command's other reads do not have
this guarantee. The current receipt's status, read before the candidate, and
the verification after a write use the ordinary doctrine reader, which can
wait on a FIFO that is already in the checkout when the command runs. After
taking the receipt-write locks, ratification reads the already selected inputs
again, compares the cached live bootstrap with what was validated, and refuses
unless the candidate hash and source token still match; request a fresh preview
after such a refusal. It checks the live bootstrap again after the final
identity read. These are point-in-time checks. A later external edit can cause
doctrine drift and needs its own preview and ratification.

## Release lock (`deploy_lock`)

A stop-the-world release (a migration job, then a new revision; #4412 L5)
runs under the environment's release lock, so only one release runs against an
environment at a time. The lock is one JSON object in an object store,
written only with the store's conditional writes. Code:
`kestrel_sovereign/features/deploy/lock.py` (the lock) and `lock_store.py`
(where it lives).

### Where it lives

Each profile names its lock in a `deploy_lock` table. Nothing defaults, so a
release refuses by name when any field is unset:

```toml
[profiles.frinz-prod.deploy_lock]
store = "azure_blob"                                     # or "gcs"
account_url = "https://<account>.blob.core.windows.net"  # azure_blob only
bucket = "deploy-locks"   # the Azure container, or the GCS bucket
key = "frinz/prod"        # one key per environment
```

Use a dedicated container or bucket, never one that holds an app's data.
Provision it yourself, before the first release: nothing creates it, and a
release refuses by name when it does not exist. The deploying identity must be
able to list, read and write objects in it, for example with Storage Blob Data
Contributor on the container or `roles/storage.objectUser` on the bucket.
Overwriting a GCS object also needs delete permission. The lock uses the same
credentials as the deploy providers: `DefaultAzureCredential` (an `az login`
works) or the GCP chain in `_gcp_auth.py`.

### Its numbers

| Name | Value | Meaning |
|---|---|---|
| `LOCK_TTL` | 15 min | How long one acquisition or renewal holds the lease. |
| `LOCK_RENEWAL_INTERVAL` | 30 s | How often the holder renews. |
| `MAX_CLOCK_SKEW` | 30 s | The assumed most two hosts' clocks disagree by. |
| `LOCK_SKEW_MARGIN` | 60 s | Added before a lease counts as expired, and taken off the holder's own window. |
| `MAX_MUTATING_CALL` | 10 min | The longest a single provider call made under the lock may run. |
| `LOCK_STORE_CALL_TIMEOUT` | 20 s | How long one call to the lock's store may take. |

The holder starts a mutation only within 4 minutes (TTL − skew margin −
longest call) of the write that last confirmed its lease. It measures that time
on both its monotonic clock and its wall clock, so a laptop that sleeps
mid-release comes back without the lock. Another release takes over a lease
that was not released only once its own clock is past `expires_at` + 60 s.
Both ends keep a call that started inside the window from overlapping a
takeover. A renewal that is refused, or whose outcome cannot be confirmed, is
not retried: the lease is lost and the release starts no further mutation.

Each acquisition takes the next **fencing token**, and releasing keeps it, so
tokens only grow. A release records the token with what it did. Cloud APIs do
not check fencing tokens, so the lock cannot stop a request a provider receives
after its caller gave up on it, or a host whose clock is wrong by more than
30 s. That is the strongest guarantee available without fencing at the
provider.

### What to do with a lock

Read the record with `kestrel deploy lock status <profile>`. Its `state`,
`holder`, `release_id`, `token` and `expires_at` say what you have:

| State | What it means | What to do |
|---|---|---|
| `held`, `expires_at` in the future | A release is running, or one stopped within the last TTL. | Find the release by `holder` and `release_id`. If it died, wait: a new release takes over after `expires_at` + 60 s. |
| `held`, `expires_at` + 60 s past | A release stopped without releasing. | Run `kestrel deploy lock status <profile>`. If its release record shows a `submit_intent_at`, the next release refuses into `failed_hold` (see [Stop-the-world releases](#stop-the-world-releases-kestrel-deploy-release)); otherwise it takes over and continues the token. |
| `released` | Free. | Nothing. |
| `failed_hold` | A release failed at or after submitting its migration, so the schema may have moved. It never expires. | Inspect the database and the revisions, using `reason` and the release's own report. Then clear it with the token you read. |

A failing release keeps trying to record `failed_hold` while the store is
unreachable, until its lease could be taken over. If it then reports that
`failed_hold` could not be recorded (`DeployLockUncertainError`), the record
may still say `held`, and the next release will take it over once
`expires_at` + 60 s has passed. Treat that release as a `failed_hold`: inspect
the database and the revisions before starting another release.

```bash
uv run kestrel deploy lock status frinz-prod
uv run kestrel deploy lock clear-hold frinz-prod --token 42 --note "<what you checked>"
```

A clear names the token it read, so it clears only the hold that was
inspected. Never delete the lock object: deletion restarts the token at 1. A
stalled holder still cannot write over the new record, because every write
carries a random per-acquisition nonce, but the token history is lost.

## Stop-the-world releases (`kestrel deploy release`)

A profile that sets `strategy = "stop_the_world"` is **released**, never
deployed: `kestrel deploy <profile>` (and the agent's `!deploy`) refuses it
and names the release command (#4412 L5, rv-4412-1 item 6). A release runs
the profile's migration job once, with nothing serving or holding the
database, then moves all traffic to a new revision that passed a strict
health gate. Code: `kestrel_sovereign/features/deploy/stop_the_world.py`
(the strategy), `release_config.py` (the profile table) and
`release_ledger.py` (the records). Rolling releases do not exist: there is
no reviewed old/new schema contract yet.

```bash
uv run kestrel deploy release frinz-prod --tag v1.4.0
```

It prints the release id, the image digest, the phase it ended at and its
outcome, then everything it recorded (`--json` for the same as JSON). It
exits 0 only when the release succeeded and its record and lock end were
confirmed.

### Profile shape

```toml
[profiles.frinz-prod]
provider = "azure_container_apps"
service_name = "frinz-api"
# ... registry, key_vault_url, managed_identity, managed_environment,
# maintenance_image, [secrets], as in "Azure Container Apps profiles" above
strategy = "stop_the_world"

[profiles.frinz-prod.deploy_lock]
store = "azure_blob"
account_url = "https://<account>.blob.core.windows.net"
bucket = "deploy-locks"
key = "frinz/prod"

[profiles.frinz-prod.release]
database = "/subscriptions/<sub>/resourceGroups/<rg>/providers/Microsoft.DBforPostgreSQL/flexibleServers/<server>"
migrate_job = "frinz-migrate"
migrate_command = ["python", "-m", "frinz.container_entrypoint", "--migrate"]
first_install_migrate_command = ["python", "-m", "frinz.container_entrypoint", "--migrate", "--fresh-install"]
migrate_env = { FRINZ_ENV = "prod" }
migrate_timeout_seconds = 2400
health_path = "/health"
health_json = { status = "ok" }
health_attempts = 10
health_timeout_seconds = 10
drain_timeout_seconds = 300
poll_interval_seconds = 5
```

Nothing defaults. An unset required field or an unknown one is refused by
name before anything is read from the backend.

| Field | Required | Meaning |
|---|---|---|
| `database` | yes | The restore point (Q3): the identifier of the database an operator would restore by point in time, for Azure Database for PostgreSQL the flexible server's resource id. Recorded before anything changes; **never acted on**. `"none:first_install"` declares there is nothing to restore and is accepted only when the release finds a first install. |
| `migrate_job` | yes | The provisioned migration job (`run_job`'s `job`). |
| `migrate_command` | yes | The command every release after the first runs. |
| `first_install_migrate_command` | no | Run instead of `migrate_command` when the release finds a first install. The record names which one ran (`migrate_command_field`). Never chosen by a flag. |
| `migrate_env` | yes | Literal environment for the job (may be `{}`). `${...}` is refused: secrets come from `[secrets]`, pinned. |
| `migrate_timeout_seconds` | yes | How long the release waits for the job to reach a terminal outcome. It must be at least the job's `replicaTimeout` (1800 s for Frinz), or `check_job` refuses before anything is quiesced. |
| `health_path` | yes | The path probed on the new revision's own URL. |
| `health_json` | no | Top-level fields the health body must report, each with exactly this value and JSON type (`true` is not `1`). A mismatch names the fields, never the values. |
| `health_attempts`, `health_timeout_seconds` | yes | The gate: at most this many probes, each bounded by this timeout, `poll_interval_seconds` apart. |
| `drain_timeout_seconds` | yes | How long quiesce, the drain read-back and a rollback may wait. Must be shorter than `MAX_MUTATING_CALL` (600 s). |
| `poll_interval_seconds` | yes | Between drain reads, job outcome reads and gate attempts. |

Every `[secrets]` and `[secret_files]` entry is pinned to one version
before the lock, and both maps are recorded. The new revision gets the
image digest, the `[secrets]` refs and the `[secret_files]` mounts. The
migration job gets the selected `[secrets]` refs as environment variables.
A shared job gets every such ref. Jobs mount no files.

### What a release does

1. **Capability check**: the backend declares every operation the strategy
   calls, before any provider call. Cloud Run declares none of the revision
   and job operations, so it is refused here by name.
2. **Exact identities**: the digest the registry reports for `--tag`, and
   each `[secrets]` and `[secret_files]` entry pinned to one version.
3. **Lock**: the profile's `deploy_lock`, renewed in the background. Before
   every mutating provider call the release asserts it still holds the lock,
   and every provider call is bounded by `MAX_MUTATING_CALL`.
4. **Recovery**: if the latest release recorded a submit intent and neither
   succeeded nor was cleared by an operator, this release refuses and leaves
   the lock in `failed_hold` (C4). It lists the backend's executions for
   that release id for the report only; an empty list never proves the job
   did not run, and the job is never submitted again.
5. **Record**: this release's record is created and named the latest.
6. **Snapshot and classify** (`list_revisions`):
   - every revision holding (the app as the infrastructure bootstraps it):
     **first install**;
   - all traffic on one application revision with a digest-pinned image:
     **upgrade**, restorable to that revision;
   - all traffic on a holding revision, application revisions present (an
     earlier release failed and was cleared): **upgrade from held**, with
     nothing to roll back to;
   - no revision at all (an infrastructure fault), traffic split, or a
     serving revision with no pinned digest: **refused by name**, nothing
     changed.
7. **Job check** (`check_job`), while the app still serves.
8. **Restore point**: `database` and the time, recorded before any change.
9. **Quiesce** (skipped on a first install, whose holding revision already
   serves), then **drained** is confirmed by listing: only the holding
   revision serves and is ready, every other revision is inactive with zero
   replicas. The time is recorded as `drained_at`.
10. **Migrate**: `run_job` with this release's record as its durable
    submit-intent recorder. The intent (`submit_intent_at`) is written and
    confirmed before the job is started. Then `job_outcome` is read until
    terminal, within `migrate_timeout_seconds`; a failed read is read
    again. Only `succeeded` continues.
11. **New revision at 0%**, its suffix the release id (never reused).
12. **Strict health gate** on the new revision's own URL: exactly `200`
    (a redirect or `204` fails), and `health_json`. The holding revision is
    never probed.
13. **Promote**, then confirm by listing that the new revision holds 100%
    and is ready, and nothing else carries traffic.
14. **Succeeded** is recorded, then the lock is released.

### When a release fails

The migration submit splits the two regimes. Every failure names its phase.

| Where it stopped | What the app is left on | Lock | What it means |
|---|---|---|---|
| Before anything changed (config, capability, resolve, lock, recovery read, record, snapshot, job check, restore point) | Unchanged | released (`refused`) | Fix the cause and release again. |
| Recovery found an earlier release that may have migrated | Unchanged | `failed_hold` | See below. |
| After quiesce, before the submit (drain, `run_job` refused with `NOT_SUBMITTED`) | Upgrade: the snapshot's serving revision, restored by `rollback` to its recorded digest. First install or held app: its holding revision | released (`aborted`; `refused` on a first install, where nothing had changed) | The database was not touched. Release again. |
| The rollback failed, or a mutating call outlasted its bound before the submit | Possibly the holding revision (503) | `failed_hold` | Nothing ran against the database; check the revisions, then clear. |
| At or after the submit: unconfirmed submit, job failed, cancelled or never terminal, revision create, gate, promote or confirm failed | The holding revision (503). This release's revision is deactivated if it exists and carries no traffic (a promote whose answer was lost may leave it serving: the record says so) | `failed_hold` | The migration may have run. See below. |
| The lock was lost | Whatever it was at that moment: no further provider call is made | `lock_lost`; `failed_hold` is attempted if the submit had started | Read the status; treat a submitted release as `failed_hold`. |

The job is never run again by a release, and nothing restores the database
automatically.

### Where the records live

Beside the lock, in the same bucket or container:

- `<key>.last-release`: names the latest release's id.
- `<key>.releases/<release id>`: that release's record, written by
  conditional writes and confirmed before the release goes on.

A record holds the image digest, the pinned secret and secret-file refs, the snapshot of
every revision before anything changed, the restore point, `drained_at`,
`submit_intent_at`, the execution id and its outcome, the new revision, the
gate's result, every mutating call with the fencing token it ran under,
notes, the failure, and an operator's clear. Job logs are not linked yet
(#4549): look the execution up by its id.

### Reading and clearing `failed_hold`

1. `uv run kestrel deploy lock status <profile>`: the lock (`token`,
   `reason`) and the latest release record. `requires_operator: true` means
   the release recorded a submit intent with no confirmed success.
2. Decide what the database needs. If there is no `submit_intent_at`, the
   migration never started. Otherwise read the execution (`execution`, or
   the job's execution history for `KESTREL_RELEASE_ID=<release id>`). To
   restore, restore `restore_point.database` to a time after `drained_at`
   and before `submit_intent_at`: nothing served or migrated in between.
3. `uv run kestrel deploy lock clear-hold <profile> --token <token> --note "<what you checked or restored>"`.
   It writes the clear into the latest release's record first, if that
   release needs an operator, then releases the lock. Run it again if it
   reports the clear unconfirmed. Clearing with the library's
   `clear_failed_hold` alone leaves the record unacknowledged, and the next
   release refuses again.
4. The app stays on its holding revision until the next release, which
   runs as an upgrade from a held app.

A first install that failed after creating its revision leaves that
inactive application revision behind, so the next release classifies the
app as an upgrade and runs `migrate_command`, not
`first_install_migrate_command`. To retry a true first install, restore the
database to empty and recreate the app with only its holding revision.

## Typical dev deploy flow

```bash
# 1. Load env
set -a && source .env && set +a

# 2. Build + push images (takes ~5 min, multi-arch via docker buildx).
#    Prints the digest the registry reports for each image.
TAG="dev-$(git rev-parse --short HEAD)"
uv run kestrel deploy build --tag "$TAG"

# 3. Deploy that tag's digest to dev
uv run kestrel deploy dev --tag "$TAG"
```

Dev service URL (stable): `https://kestrel-dev-7jpbsywhdq-uc.a.run.app`

DEV publishes a signed A2A Agent Card for the `kestrel-demo` registration
at `/.well-known/agent-card.json`. Its public signing DID is
`did:web:agents.kestrelsovereign.com:kestrel-dev-a2a`. The companion demo
has its own DID and per-agent card. The DEV profile loads
the pinned encrypted identity bundles, matching data key and SQLite seeds
from read-only Secret Manager mounts declared in `[profiles.dev.secret_files]`.
Bootstrap checks the configured data directory, snapshot hash and signing
keys before restoring each seed. The restored database records the boot
identifier and signing-key fingerprint. The host retains the installed file's
identity for the boot lifetime and checks it during onboarding, card reads
and signed requests. Replacing the SQLite file requires a fresh host boot. The separate
`multi_agent.a2a-dev.seeds.toml` manifest selects the demo registrations and
remains in place when the runtime saves roster edits. The DEV host
publishes native A2A for the two demo registrations. The existing Kestrel
registration still handles its DEV GitHub webhook and stays out of public A2A
discovery. The published roster and ephemeral tenant settings apply to the
co-hosted fleet. Per-agent process launchers configure discovery on each
server individually.
Cold starts restore the initial demo state. Each agent initialization
assigns a fresh A2A tenant, including when an agent is reloaded.
Both signing DIDs stay stable. A2A requests signed for a previous tenant
cannot reach the new task and replay stores.
The seeded profile requires one server worker per instance. Keep service
traffic on one revision. The health check requires both public
cards and identifies the responding Cloud Run revision. When traffic is still
pinned to the previous revision, deploy reports
the new revision's readiness as unknown. Verify the new revision's health
and both cards using its zero-traffic tag before switching.

When provisioning an independent DEV service in a new GCP project, first
set its own HTTPS authority and signing DID, then publish that DID's
verification document. Create a private ceremony directory outside the image
build context with `mktemp -d`. Incept each test/demo identity there and
export its encrypted keys with
`python -m kestrel_sovereign.identity.custody_bundle create`. Capture its
closed SQLite database as an XZ file. Record the compressed file's SHA-256
digest and the DID document's signing-key fingerprint in the seed manifest.
Provision those files and the matching data key into the Secret Manager
entries specified by the profile. Repeat
identity and database provisioning for the companion demo.
Grant the DEV runtime service account Secret Accessor on those entries and
verify each referenced numeric version is enabled with
`gcloud secrets versions describe` before deployment.
The normal `kestrel deploy secrets sync` command manages env-var secrets.

## GitHub Actions

| Workflow | Trigger | Purpose |
|---|---|---|
| [`deploy.yml`](../../.github/workflows/deploy.yml) | `v*` tag push (via `Publish to PyPI`) or manual | Calls `uv run kestrel deploy build --tag <tag>` then `kestrel deploy dev` / `prod --tag <tag>` |
| [`ci.yml`](../../.github/workflows/ci.yml) | Every PR/push | Unit + integration tests |
| [`clean-install.yml`](../../.github/workflows/clean-install.yml) | Scheduled | Verify `pip install` works from clean venv |
| [`weekly-analysis.yml`](../../.github/workflows/weekly-analysis.yml) | Weekly cron | Codebase analysis reports |

Set the repository Actions variable `KESTREL_PROD_AUTO_DEPLOY` to `false` to
pause automatic production rollout during a recovery or traffic hold. Version
tags still publish and sign the package and deploy DEV. When production is
ready for rollout, remove the variable before publishing the next release.

## Secrets

Stored in GCP Secret Manager. `kestrel deploy secrets sync` reads `.env` and
creates / updates secret versions per the `[profiles.*.secrets]` map in
`deploy_config.toml`, and reports the version number each one added
(`-> name:version`, `ref` in `--json`). The deploy command mounts them as env
vars on Cloud Run, each pinned to one version number (see
[Release contract](#release-contract-tags-digests-and-pinned-secrets)).
Names in `[secret_sync].operator_managed` are provisioned separately and
excluded from both all-profile and single-profile sync.

| Secret | Purpose |
|---|---|
| `kestrel-openai-key` | OpenAI API key |
| `kestrel-prod-openai-key` | Operator-managed audit credential used by the prod profile |
| `kestrel-prod-constitution-source` | Pinned governing Constitution bytes |
| `kestrel-prod-constitution-descriptor` | Pinned Sovereign-signed source descriptor |
| `kestrel-prod-constitution-root` | Pinned Sovereign public DID document |
| `kestrel-anthropic-key` | Anthropic API key |
| `kestrel-api-key` | Internal Kestrel API key |
| `kestrel-data-key` | Encryption key for agent data |
| `kestrel-prod-hold-pair-id` | Pinned UUID of the pre-provisioned PostgreSQL Hold pair |
| `kestrel-session-secret` | Session cookie signing |
| `kestrel-google-client-id` / `-secret` | Google OAuth |
| `kestrel-lighthouse-key` | Lighthouse pricing/oversight feed |
| `github-read-kestrel` | GitHub PAT for private package installs |
| `github-app-id` | Kestrel GitHub App ID |
| `github-app-private-key` | Kestrel GitHub App PEM |
| `github-app-webhook-secret` | Webhook HMAC secret |

Rotate by adding a new secret value to `.env` and re-running the sync, then
redeploy: a running revision keeps the version it was deployed with.

```bash
uv run kestrel deploy secrets sync
uv run kestrel deploy dev --tag "$TAG"
```

Or directly via `gcloud`:

```bash
gcloud secrets versions add <secret-name> --data-file=<path>
```

## Kestrel GitHub Bot — update flow

The Kestrel GitHub bot is the hosted GitHub App/webhook service that answers
project issues and discussions. It is an application surface, not a
`kestrel-feature-*` package for arbitrary agents. Its source code (and the
codebase it reads when answering questions) is baked into the Docker image at
build time.

**When you change source code, it won't reflect on the agent until you redeploy:**

```bash
set -a && source .env && set +a
TAG="dev-$(git rev-parse --short HEAD)"
uv run kestrel deploy build --tag "$TAG"
uv run kestrel deploy dev --tag "$TAG"
```

The agent uses `min-instances=1` to stay warm (LLM calls exceed GitHub's 10s webhook timeout, so responses are async — instance must persist after returning 200).

**Long-term:** Auto-deploy on merge to main via GitHub Actions (see #TBD).

## MultiAgent vs single-agent

The dev deployment runs **multi_agent mode** — a single `kestrel_sovereign.server:app` process co-hosts every agent in-process via `AgentManager`. See [`server.py`](../../kestrel_sovereign/server.py) for the consolidated host+agent application. (The legacy proxy host `host.py` and the `kestrel start --subprocess` launch mode were retired in #2382.)

Two agents ship in the default multi_agent image:
- `Kestrel` (port 8801) — main agent and GitHub bot webhook target
- `kestrel-demo` (port 8802) — demo agent for UI examples

The `/webhooks/github-app` endpoint is served by `server:app` and dispatched to the target agent in-process.

To import a document into a running agent, send a multipart `POST` to
`/api/agent/attachments/import` (single agent) or
`/api/agents/<name>/api/agent/attachments/import` (multi-agent host) with the
Sovereign `X-API-Key` header. Set `file` to a UTF-8 `text/plain` or
`text/markdown` upload of up to 10 MiB, and supply the form fields `source`,
`imported_by`, `imported_at` (ISO 8601 with a timezone), `marked_imported=true`,
and optionally `source_session_id`. The agent needs an active embedding profile
and a privacy mode that permits persistent writes. Search with `!memory docs`
or `search_documents` to see the content and provenance. If indexing fails,
submit the same bytes again. The content hash identifies the file, the first
import's provenance is retained, and a retry repairs an incomplete index.

## Troubleshooting

### Webhook returns 401 with `{"detail": "Invalid or missing API Key"}`
The server's auth middleware is rejecting the request. Check [`server.py`](../../kestrel_sovereign/server.py) — `/webhooks/` paths must bypass API key auth.

### Webhook returns 200 but agent doesn't respond
Check the webhook delivery page on GitHub. Response body includes diagnostic info in dev mode. Common issues:
- Installation ID missing from payload → App not installed on the repo
- `no_mention` in diag → comment missing `@kestrel` trigger
- LLM error → check Cloud Run logs for the actual exception

### Long gaps in the log, or `Distributed Stop owner FENCED`
Something held the server's event loop, which every agent turn shares. The
event-loop stall watchdog (`kestrel_sovereign.event_loop_watchdog`) logs one
`WARNING` once the loop's heartbeat is more than `stall_threshold_seconds`
overdue (default 1.0 s), naming the task that holds the loop and, when that
task is an agent's turn, the agent (on Python 3.12 and later), with the loop
thread's Python stack at that moment; the frame holding the loop is the last
one. An `INFO` line follows when the loop resumes: the block lasted at least as
long as the heartbeat ran late and at most the time since the previous
heartbeat. If the `WARNING` says the watchdog thread itself woke late
(something held the GIL), its stack was sampled after the fact and may show the
frame just past the blocking call; with no stack at all, the loop resumed before
the watchdog thread could look. The `[event_loop_watchdog]` section of
`kestrel.toml` sets the threshold, the heartbeat interval and `enabled`; see
`kestrel.toml.example`.

A stall delays every agent, including the delivery of a Stop, until the loop
runs again. It no longer fences the Distributed Stop owner (#3889): the owner
lease is renewed by a heartbeat thread with its own event loop and its own
connection to the Stop database, so it keeps renewing while the loop is
blocked. That heartbeat proves the process is alive, not that the loop is
responsive.

Since #4280 the lease is one row per owner identity in `stop_owner_leases`,
renewed by one statement. On SQLite that table is alone in its own file in the
host database's directory, `<host database name>-stop-owner-leases.db` (for
the default, `host-features-stop-owner-leases.db`), created `0600` in the same
private directory. On PostgreSQL it is in the Stop database. A transaction held
open on the host database, or a lock on one of the owner's generation rows, no
longer holds the renewal back: before #4280 a renewal waited behind ordinary
host-database writers for the writer slot, and six fences between 2026-11-16
and 11-28 spent 0.8 to 2.1 s there. Only the lease row's own writers, and the
volume's write latency, can hold a renewal back now.

A renewal says where its time goes (#4081). The attempt in flight is in one
phase at a time: `open` while the heartbeat opens its connections; on SQLite
`slot_wait` until `BEGIN IMMEDIATE` returns with the lease file's writer slot,
then `write`, `commit`, `clock`, the one read of the lease store's clock after
the statement, and `inventory`, the read of the owner's generations from the
Stop database after the lease statement committed. On PostgreSQL every attempt
begins in `open` until its transaction holds a connection: the heartbeat's
pool connects only when its first transaction asks it for a connection, and
again after it loses one, so connecting to the database is `open`. Then
`write`, where a wait for a lock on the owner's lease row falls, `commit`,
`clock` and `inventory`. A renewal that changed no row reads its row back in
`commit`, then reads the clock in `clock` (#4300). Time in `slot_wait` means
another connection held the lease file's writer slot; time in `commit` is the
commit itself, so the volume's write latency, or, for a renewal that changed
no row, its read-back; time in `clock` is the clock read, which before #4300
was counted in `commit`. An attempt that takes a quarter of the lease or more
logs one `WARNING` once it finishes, `Distributed Stop owner renewal was
slow`, with every phase's duration and how it ended: `renewed`, `failed
(<exception type>)`, or, for a renewal that changed no row, `declined: it
found the lease ended` (or `missing`) `, so it renewed nothing` (#4337).

On SQLite, any transaction that waits for the writer slot, or holds it, for
0.5 s or more logs one `WARNING`: `Slow SQLite transaction on <file>: task
'<name>' waited W s for the writer slot and held it H s until it was
committed`, followed by the stack of the code that opened it: each frame's
file, line and function, never its source, so it carries no SQL and no
parameters. A long hold names the holder; a long wait names a transaction held
back by it. The hold ends when a COMMIT or ROLLBACK that ended the transaction
returns without raising, and the warning says which:

- `until it was committed`, or `until it was rolled back` after a failure;
- `until it ended after its commit raised`: a COMMIT that raises may still
  have taken effect, so this says only that the transaction is over;
- `until the rollback it handed off when it was cancelled returned`: a
  cancelled transaction returns at once and leaves its rollback to a
  background task, which holds the slot until that ROLLBACK returns. Its task
  name and opener are taken when it is cancelled, and its one warning is
  logged when that task ends, with the hold running to the ROLLBACK's return.
  One cancelled before `BEGIN IMMEDIATE` returned says `did not acquire it
  before it was cancelled; its rollback returned R s later`, since SQLite may
  have granted the slot after the cancellation and before the rollback;
- `until it was cancelled during close`: a transaction cancelled while its
  backend closes leaves its rollback to `close`, which closes the connection
  and so releases the slot. The hold is measured to the cancellation, and the
  threshold applies, so a shutdown does not log every transaction it cancels.

When no such return is seen, the release is not confirmed, and the
transaction may hold the slot until its connection closes. That is logged once
whatever the durations: `SQLite transaction on <file> may still hold the
writer slot: task '<name>' waited W s for it and held it at least H s; its
release was not confirmed (<exception type>)`, with the same stack and the
type of the failure, never its message. It follows a ROLLBACK that raised
(for example one an authorizer refused), a cancellation the backend could not
hand off, and a handed-off rollback that failed or was cancelled. `H` runs to
the last moment the transaction was known to be open: once its COMMIT was
issued, that is the COMMIT's start, since the transaction may have ended on
the connection's worker without being seen, and after a failure that SQLite
rolled back on its own it is `0`. One cancelled before
`BEGIN IMMEDIATE` returned says `did not acquire it before it was cancelled;
the release of a slot it may have taken then was not confirmed`. Every SQLite
transaction takes the slot, a read-only one included (#4040). Nothing records
the holder on PostgreSQL: a renewal held back by a row lock shows only as time
in `write`.

The `FENCED` line names what the owner saw, then when the registry last
observed the heartbeat: `The registry last observed the owner heartbeat N s
earlier`. The registry observes from its relay every poll interval, so `N`
close to the lease or longer means the server's loop did not observe either,
and the lapse was noticed late. It then says how many in-flight generations
this fence self-fenced, and ends with the registry's totals since the process
started, this fence included: `Fences by this registry, this one included: W
that cancelled work, I that cancelled nothing.` Only `W` counts fences that
cancelled turns. `I` counts fences of an idle owner, such as an identity that
lapsed while its heartbeat thread was down (#4295). The
`distributed_invocation_owner` check in `/health/detailed` carries the same
two totals as `details.fences_cancelled_work` and
`details.fences_cancelled_nothing`. The reasons (#4280):

| Reason the `FENCED` line gives | What happened |
|---|---|
| `owner lease not renewed for N s (lease is L s): <heartbeat state>` | The registry found no accepted renewal within the lease. The rest says why: the heartbeat thread exited, naming why; a renewal has been in flight for `N` s, naming the phase it is in and how long it has been there (`its renewal has been in flight for 2.0 s, 1.9 s of it in slot_wait`); a renewal took the lease or more, naming the phase it spent longest in; or the last renewal failed, naming the exception and how long ago the last successful renewal started. A failed attempt alone never fences: renewals that succeeded while the loop was blocked still hold the lease. |
| `owner lease not renewed for N s (lease is L s): the heartbeat's next attempt began a lease or more after its last accepted renewal, so it renewed nothing; <where the lease went>` | The heartbeat itself found the gap: its next attempt began a lease or more after that identity's last accepted renewal, so it issued no renewal and never renews that identity again. It fences whichever thread runs first, even when the loop was blocked too. Where the lease went is read from that last accepted renewal (#4300): `its last accepted renewal took T s, P s of it in <phase>, so the lease ran out inside it` when the renewal itself took the lease or more, or `its last accepted renewal finished on time, taking T s, and the gap came after it: the next attempt began G s after it finished` otherwise, such as a thread that was paused or restarted. The phase is named whenever the renewal took a quarter of the lease or more. `; its last renewal failed (<exception type>)` follows when that thread's own last attempt at the identity failed: renewals that kept failing past the lease, noticed by the heartbeat before the registry, which would have named the same failure. An idle owner is fenced this way too, with 0 generations in flight, and is re-established under a new identity; a turn arriving then is admitted under the new identity. |
| `owner lease was declared ended: its renewal changed no row and the lease row has ended_at set` | A waiting Stop on some replica judged this owner's lease a lease old by the database clock and declared it ended. The renewal that followed changed nothing. The Stop's generations were moved to the unresolved ledger. `... and the read-back failed (<exception type>), so it took no clock reading` means the renewal changed no row and its check of why failed: it is treated as ended. `; its clock read failed (<exception type>), so it took no clock reading` means the check found the row ended but the clock read after it failed. |
| `owner lease row is missing: its renewal changed no row and found no lease row` | The owner's lease row is gone. Rows are never deleted, so the lease file was replaced or restored apart from the host database, or a row was removed by hand. The row is never recreated for that identity. `; its clock read failed (<exception type>), so it took no clock reading` means the clock read after that check failed. |
| `durable generation was lost: the owner heartbeat's renewal found it removed` | A renewal's inventory no longer had an in-flight generation. Another replica retired it, as a Stop on a host from before #4280 can (see [Distributed Stop owner lease upgrade](#distributed-stop-owner-lease-upgrade-4280)), or it was removed by hand. It is named so even when the server's loop had not observed the heartbeat for a lease: before #4300 that case was named as a lapse whose own reason said the last renewal had just finished. |
| `original execution control retained by Stop settlement` | See below. |

None of the lease outcomes fences on a clock alone: the renewal is one
`UPDATE` of `renewed_at` where `ended_at` is null, with no clock condition. A
renewal that changes its row proves no declaration had committed.

- `original execution control retained by Stop settlement`: a renewal raised
  execution control, such as a lost COMMIT acknowledgement
  (`ExecutionCommitOutcomeError`), logged just before by the heartbeat as
  `renewal raised execution control`. That includes control raised by the
  read-back or the clock read of a renewal that changed no row, which then
  fences as control, never as `declared ended` or `row is missing` (#4300).
  Unlike an ordinary error it is never retried: the heartbeat renews nothing
  more, every later admission is refused with that error, and shutdown raises
  it, as before the heartbeat had a thread of its own. An admission in
  progress receives that error too, not a self-fence. No turn is recorded as
  completed after it, even one whose completion was already waiting for the
  database: each turn's row is kept as unresolved, so a Stop for it returns
  `unreachable`. Ownership is not re-established in that process; it admits
  work again only after a restart.

Every reason ends with how far the two clocks moved between the last two
renewals the registry observed: `between the last two observed renewals the
wall clock moved +W s and the monotonic clock +M s`, followed by `: clock
discontinuity` when `W` exceeds `M` by a second or more (#4081). The wall clock
is the Stop database's, read once by each renewal; the monotonic clock is the
process's own. Before two renewals have been observed the reason says the gaps
are unknown.

A renewal that changed no row (`declared ended`, `row is missing`) reads the
lease store's clock once more, after its read-back and only then (#4300). Its
reason ends instead with the gaps from the last observed renewal to it:
`between the last observed renewal and the renewal that changed no row the
wall clock moved +W s and the monotonic clock +M s`, with the same `: clock
discontinuity` tag. When its read-back or that clock read failed, its reason
says it `took no clock reading`, and the gaps are the last two observed
renewals' as above.

#### A busy lease volume (#4346)
The owner lease is 2.0 s (`STOP_OWNER_LEASE_SECONDS`). The server does not
read it from `kestrel.toml`. On SQLite every renewal commits to the lease
file, which is in the host database's directory. A commit waits for the
device. So a device that stalls a commit for longer than the lease fences the
owner, whatever the host is doing.

Everything that writes to that device shares it with the lease: agent
databases kept there, the system temporary directory, test runs, throwaway
database containers, backups. On 2026-12-02 commit stalls of 2.3 to 9.4 s
fenced one host seven times. The owner was idle each time, so no turn was
cancelled. A heavy test run on the same host the next night caused 33 fences.

**Diagnose it.** All three signs should agree:

1. The `FENCED` line names the phase `commit`. The reason reads `its renewal
   has been in flight for N s, P s of it in commit`, `its last renewal took
   T s, P s of it in commit`, or `its last accepted renewal took T s, P s of
   it in commit, so the lease ran out inside it`. Time in `slot_wait` is a
   different fault: another connection held the lease file's writer slot.
2. Other SQLite databases on the same device log `Slow SQLite transaction on
   <file>` in the same second. The stall shows as time held, since the hold
   runs until the COMMIT returns. They share the device with the lease file
   and nothing else.
3. A bare `sqlite3` commit stalls too. Run this in an empty scratch directory
   on the lease volume while the load runs. Never point it at the lease file.

   ```bash
   sqlite3 probe.db "PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS t (x);"
   while true; do
     date -u +%H:%M:%S
     /usr/bin/time -p sqlite3 probe.db "INSERT INTO t VALUES (1);" 2>&1 | grep real
     sleep 1
   done
   ```

   A `real` near the lease or longer is a stall that would have fenced the
   owner. Delete the scratch directory afterwards.

If the `FENCED` line carries `: clock discontinuity`, read [Host sleep and
other clock discontinuities](#host-sleep-and-other-clock-discontinuities)
first.

**Move the load off the lease volume.** The fence rule itself stays as it is.

- **Test temporary directories.** A Talon job inherits `TMPDIR` from the host
  process. Set `[talon.policy] job_tmpdir` to a directory on another volume
  (kestrel-feature-talon 0.6.0,
  [kestrel-feature-talon#83](https://github.com/KestrelSovereignAI/kestrel-feature-talon/issues/83)).
  Each dispatch then gets its own directory beneath it, mode `0700`, and
  `TMPDIR`, `TMP` and `TEMP` point at it in the spawned engine only. Each
  `talon_verify` command gets one the same way. The directory is removed when
  the job ends, and the job records the outcome as `job_tmpdir_cleanup`. A
  directory that cannot be used refuses the dispatch: nothing falls back to
  the host's temporary directory. It needs kestrel-talon 0.5.3 or later,
  which keeps its same-repository lock in the git common directory and not
  under `TMPDIR`; an older engine is refused.
- **Keep that path short.** A Unix socket path is at most 104 bytes on macOS
  and 108 on Linux. A socket made under `TMPDIR` counts the whole path against
  that.
- **Your own test runs.** Set `TMPDIR` to another volume before a heavy test
  run on the host.
- **Throwaway database storage.** A database container writes to Docker's
  disk image. Where that image lives is a Docker setting on the host. Move it
  to another volume.
- **Backups.** Run them in a quiet hour, when no heavy test run is going.

`job_tmpdir` does not cover two things: a command that writes to a literal
`/tmp` path, and Docker's disk image.

**Alarm.** A fence that cancelled work reopens #4346. That is a `FENCED`
line reporting `N in-flight generation(s) self-fenced` with N above 0, or a
line whose first total (`W that cancelled work`) is higher than on the
previous `FENCED` line. The total alone is not the rule: it counts every fence
since the registry was built, so after one fence that cancelled work every
later idle fence still prints it above 0. `details.fences_cancelled_work`
above 0 in the `distributed_invocation_owner` check of `/health/detailed`
says the same since the process started. Fences that cancelled nothing are
not the alarm. Both totals start again from 0 when the registry is rebuilt,
so the log line is the lasting record.

Kestrel has no durable alarm for this. Nothing in the host watches the
`FENCED` line or the health total and notifies anyone. Until one exists, an
operator has to watch the log or poll `/health/detailed`, and a watcher run
from an operator's session ends with that session.

As of 2026-12-03 this is not proven closed. With `job_tmpdir` on another
volume, two full Talon jobs ran with no fence in about four hours, one of them
a 98-file test run with six workers. One day is not proof, so #4346 stays
open.

#### Host sleep and other clock discontinuities
`renewed_at` is written and judged by the lease store's wall clock, while the
owner judges its own lease by `time.monotonic()`. A host that sleeps stops the
monotonic clock and not the wall clock, and so does a wall clock stepped
forward. On macOS this includes a thermal-emergency sleep (`pmset -g log` shows
`Entering Sleep state due to 'Thermal Emergency Sleep'`), which happens even
while `caffeinate` holds an assertion. On 2026-11-28 two such sleeps fenced the
prod host, and before #4081 each fence cancelled every in-flight turn.

Since #4280 a renewal has no clock condition, so a clock discontinuity alone
fences nothing: on waking, the next renewal renews the lease row and the turns
go on. Only a Stop that is waiting when the wall clock jumps can end the owner:
its declaration judges `renewed_at` a lease old by the database clock and
declares the lease ended before the owner's next renewal. The owner then fences
with `owner lease was declared ended`, and the Stop is honoured. That window is
one poll interval, an accepted cost. That reason ends with the gaps from the
last renewal before the sleep to the renewal that changed no row after it, so
it carries the `clock discontinuity` tag (#4300), unless that renewal took no
clock reading.

A declaration never waits for the host database: it runs on the lease store,
on its own, before the Stop database's transaction, as one compare-and-swap on
the `renewed_at` text it read. A renewal that committed after that read makes
it change nothing. A generation moves to the unresolved ledger only once its
owner's lease row has `ended_at` set, conditioned on the generation and its
owner.

Keeping the host awake and cool is still the operator's remedy: for the whole
sleep the host renews nothing and answers no one, and a Stop waiting on another
host may end its lease, which then fences as declared ended.

### Process exit and the heartbeat thread
The heartbeat thread is a daemon, and it also stops once the thread that runs
the server's loop has ended, so it never keeps a process alive. A process that
dies or hangs entirely stops renewing, and its lease expires on schedule.

If the heartbeat thread itself dies in a running process, the host logs
`Distributed Stop owner heartbeat thread has exited (<cause>)` within one relay
interval, whether or not a turn is running. Turns in flight fence once their
lease lapses, as above, and ownership is then re-established under a restarted
heartbeat. Otherwise the next new turn restarts it, and is admitted only once
the restarted thread has renewed the owner lease. A thread restarted a lease or
more after the identity's last accepted renewal finds that identity lapsed
(#4280) and fences the idle owner; the turn is then admitted under a new
identity once the heartbeat has renewed it. A turn whose restarted thread does
not renew is refused, and is never admitted only to be fenced a lease later:
with `distributed Stop owner heartbeat was restarted and has not renewed the
owner lease`, followed by the heartbeat's state, once that thread has exited
or a lease has passed since the restart; or, once the identity has lapsed and
a new one could not be renewed either, with `distributed Stop owner lease was
lost and could not be re-established`, followed by why.

No turn is admitted under an owner identity before the heartbeat's first
accepted renewal of it, which creates its lease row (#4280). After a boot whose
heartbeat cannot renew within one lease, turns are refused with
`distributed Stop owner heartbeat has not renewed the owner lease since it
started`, followed by the heartbeat's state, and health reports the same. A
boot thread that exits before that first renewal is reported at once too, and
the host starts another one once a lease has passed since the boot thread
started, without waiting for a turn. Health names the boot thread's failure until the new
thread renews the owner; that renewal clears it under the same owner and
epoch, because nothing had been renewed that could lapse.

From then until the heartbeat renews the owner, health says so (#3987):
`/health` fails readiness, and the `distributed_invocation_owner` check in
`/health/detailed` names `the owner heartbeat was restarted and has not renewed
the owner lease`, followed by the heartbeat's state (for example `its last
renewal failed (ConnectionError)`, or `a new heartbeat thread could not be
started (RuntimeError: can't start new thread)` when the runtime cannot create
a thread). A restarted thread that exits before renewing, or never started, is
reported at once, and the host starts another one a lease after that one
started, without waiting for a turn. Health keeps reporting the failure while
that next thread has not renewed, naming it and then `the next restart has not
renewed it yet` with the new thread's state; a turn arriving then waits up to
one lease for the new thread, as above. The first renewal of the owner clears
it under the same owner and epoch only when that renewal comes within a lease
of the identity's last accepted renewal. A thread that starts a lease or more
after it, as the host's own restart of a failed restart always does, finds the
identity lapsed (#4280) and fences the idle owner. Health then names the
lapse, followed by the restart failure it still holds (`; the owner heartbeat
was restarted and has not renewed the owner lease; when that failure was
recorded, N s ago, the heartbeat's state was: …`) and, once re-establishing
ownership has been attempted, `; re-establishment failed: …`. The state it
names is the one read when the restart was found to have failed, which a
newer thread may have moved on from (#4300).
It clears when ownership is re-established under a new identity and epoch.

A heartbeat thread that renewed the owner and then exited, while no turn is in
flight, is left to the next turn, as above: the host does not restart it
before then, since a thread that keeps dying would otherwise be restarted in a
loop. Until that turn, health reads `idle_heartbeat_down` (#4295). It is a
warning, not a fence: turns are admitted, `/health` passes readiness, and the
`distributed_invocation_owner` check in `/health/detailed` reports `warn`
with `Invocation owner heartbeat thread is not running while the owner is
idle; admission restarts it`, followed by the epoch and the heartbeat's state,
for example `(epoch 1: the heartbeat thread has exited (it raised
RuntimeError) while the owner holds no work; the next admission restarts
it)`. The turn that restarts it a lease or more after the identity's last
accepted renewal pays for a fence that cancels nothing and a re-establishment
under a new epoch, as above. Those fences are counted apart from fences that
cancelled turns (see the `FENCED` line above).

The owner's health is one of three states:

| State | Admits turns | `/health` | `distributed_invocation_owner` check |
|---|---|---|---|
| `healthy` | yes | passes | `pass` |
| `idle_heartbeat_down` | yes | passes | `warn` |
| `self_fenced` | no | 503 | `fail` |

Every agent on a host shares one Stop registry, so `idle_heartbeat_down` turns
every agent's detailed health `degraded` at once. The fleet rollup reports the
worst agent's state, so on a multi-agent host the top-level `status` of
`/health/detailed` reads `degraded` too: a warning that every agent shares
stays a warning (#4316). In this case the HTTP code stays 200 and `/health`
still passes readiness. Read the per-agent `distributed_invocation_owner`
check to tell this warning from a fence.

Server shutdown stops the heartbeat and waits for its thread to exit and close
its connection. If it has not by the end of the Stop close budget, shutdown
fails with `Distributed Stop owner heartbeat has not retired`, naming the
thread or the connection, and keeps the Stop registry and its database open
rather than closing them under a renewal that may still hold a transaction.

### A subagent is refused with `exceeded its context budget`
A feature subagent measures each request before sending it, as an upper bound
on its tokens taken from the request's bytes (#4068): tiktoken's count was 43%
low for a Claude request on 2026-11-13. Each refusal logs one `WARNING`,
`[SUBAGENT <feature>] refused: bound=... count=... budget=... model=... route=...`,
where `count` is the old tiktoken figure, so the refusals can be counted. The
bound overstates ordinary prose, so a prose-heavy subagent is refused at about
half its real window until compaction lands (#4067).

The bound learns from the counts providers report. Its values live in
`token_bound_ratchet.json`, beside the context-limit cache
(`$KESTREL_CONTEXT_LIMITS_CACHE_FILE`, default
`~/.kestrel/discovered_context_limits.json`). Each value is stored with the
sizes and counts of the sample that moved it, never content. Delete the file,
or one entry, to reset it; a running host picks the change up. A missing or
unreadable file means the starting values, and the gate still refuses.

Every host sharing the file publishes one value at a time under
`token_bound_ratchet.json.lock` beside it: it re-reads the file and keeps the
stricter value, so a host never overwrites a lower `bpt_min` or a higher
`overhead` another host wrote. A writer waits at most 250 ms for that lock,
because the wait blocks the event loop every co-hosted agent shares. A value
that cannot be published logs `Could not persist token bound ratchet` and is
held in that process until it exits, or until the file holds a value as strict
(the next publish of that key writes the stricter of the two). Deleting the
file does not reset a held value that never reached it; every load of the file
logs a warning naming such values. A sample observed in a volatile privacy
mode is never written: it is kept in memory for that agent's privacy epoch
only, and another agent on the same host neither uses it nor drops it. A
response from a model outside the family the request was bounded for is not
learned from, and logs `Token bound sample not learned`. A `prompt is too long`
rejection is learned under the route that rejected it, which can differ from
the route of the subagent's previous response; one whose route is not known
is not learned, and logs `size rejection not learned`.

### Logs not appearing in Cloud Run
Python `logging.info()` calls from request handlers don't always reach Cloud Run's structured log pipeline. Use `print(json.dumps({"severity": "WARNING", "message": "..."}), flush=True)` for debugging.
