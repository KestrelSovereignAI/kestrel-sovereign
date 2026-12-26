---
type: Security Guide
title: Phoenix Trace Custody
description: Private placement, creation, migration, and recovery rules for the host-supervised Phoenix trace store.
status: active
owner: security
canonical: true
privacy: public
---

# Phoenix trace custody

Phoenix stores observability data that can contain user prompts, model outputs,
tool inputs and results, provider metadata, and exception details. Kestrel treats
the complete Phoenix working directory as sensitive host data rather than
source-tree output.

## Storage resolution

Kestrel resolves the working directory in this order:

1. `KESTREL_PHOENIX_WORKING_DIR`, when explicitly set;
2. `<KESTREL_HOME>/host-data/phoenix`, when `KESTREL_HOME` is explicitly set;
3. `~/.kestrel/host-data/phoenix` otherwise.

The default intentionally does not use marker discovery or the current source
checkout. Launching Kestrel from a clone must not make that clone a trace-data
root. Set `KESTREL_HOME` or `KESTREL_PHOENIX_WORKING_DIR` when an operator wants
an explicit data volume.

## Creation and startup gate

Before Kestrel advertises the local Phoenix OTLP endpoint to the host or spawned
agents, the supervisor performs a custody preflight:

- the host-data and Phoenix directories must be real directories, never links,
  and are created or restricted to mode `0700`;
- every existing directory below the store is restricted to `0700`;
- every existing regular file is restricted to `0600`;
- symbolic links, multiply linked files, and special files fail closed;
- `phoenix.log` and `phoenix.pid` are opened without following links and made
  `0600` before data is written, and `phoenix.pid` is read without blocking,
  so a FIFO planted there is refused rather than hanging the boot; and
- the Phoenix child starts with `umask 077`, so `phoenix.db`, `-wal`, `-shm`,
  temporary files, and future child-created files are private from their first
  inode.

If the preflight cannot establish custody, Kestrel does not auto-wire
`OTEL_EXPORTER_OTLP_ENDPOINT`, does not start Phoenix, and leaves `/phoenix`
returning `503`. An operator-supplied external OTLP endpoint is not changed.

## Port ownership

A collector belongs to a host only because that host process spawned it.
Occupying the configured port proves nothing, and neither does a PID record:
every host defaults to the same ports (`KESTREL_PHOENIX_PORT`, default `6006`,
and `KESTREL_PHOENIX_GRPC_PORT`, default `4317`), and a PID can be reused.

### Handle-only ownership

Kestrel supervises exactly one process: the Phoenix child it spawned in the
current host process, held through its own process handle. While that handle
reports the child running, the child has not been reaped, so the kernel cannot
give its PID to another process. The child is stopped through that handle and
nothing else is ever signalled. Kestrel never adopts, proxies to, or signals a
process it found through `phoenix.pid` or the operating system's listener
table.

The handle pins the PID only while nothing reaps the child behind the
supervisor's back, so every poll, signal and reap of it, and every change of
the handle itself, goes through one lock in the supervisor. Python's
`Popen.send_signal` polls and then signals without holding its own lock across
both, so another thread's reap in between could otherwise free the PID before
the signal (bpo-38630). Under the supervisor's lock the startup worker, the
event loop's ownership checks and shutdown cannot interleave that way. The PID
the ownership check reads always comes from the live handle, never from a
stored record. Two assumptions remain:

- nothing else in the process reaps children generically (`waitpid(-1)`,
  `os.wait()`, or a child watcher that waits for any child). The Kestrel
  package contains none; third-party libraries are not audited;
- the kernel does not auto-reap children. If `SIGCHLD` is ignored, Kestrel
  refuses to spawn Phoenix. The equivalent `SA_NOCLDWAIT` flag cannot be read
  from Python and is not checked.

### At boot

Kestrel checks two things twice: in the host lifespan before the custody
preflight, and again in the background start just before launching. It fails
closed if either is not clear:

- **The PID record.** `phoenix.pid` holds the last child's `pid`,
  `started_at`, `root`, `port`, `grpc_port` and, where the kernel provides one,
  its `birth_id`. That is Linux's boot-relative start tick count or the
  kernel's unique process ID on macOS. The record is written to a private
  staging file and renamed into place. It is discarded only when the shared
  rule (`ProcessManager.identify_recorded_process`, using the birth identity
  where available) proves it stale: nothing runs as its PID, or what does
  belongs to another process lifetime. Anything else is refused as a possible
  **orphan** of an earlier run, including a matching live process, a
  pre-ownership bare PID, a PID the operating system will not describe, and a
  record that is unreadable, malformed or linked. The refusal names the PID and
  the record to remove once the operator has confirmed what it is and stopped
  it.
- **The ports.** Both configured ports must be free. Any holder the listener
  table names is refused as a **collision**, as is a port that a bind attempt
  on `127.0.0.1` or `0.0.0.0` finds taken. The listener table only supplies
  PIDs for the message; it is never ownership evidence. Kestrel never connects
  to a port to find out who holds it.

On a refusal at the lifespan check, Kestrel logs the reason, does not auto-wire
`OTEL_EXPORTER_OTLP_ENDPOINT` or `KESTREL_OTEL_PROJECT`, does not spawn, does
not signal anything, and leaves `/phoenix` returning `503`. `/health/detailed`
reports the reason under `tracing`. The second check runs after the lifespan
has already auto-wired the endpoint (agents start meanwhile). A refusal there
spawns and signals nothing, and withdraws the endpoint, but only agents started
after that point are kept from it (see below).

**Lost behaviour: automatic orphan cleanup.** Earlier releases adopted a
still-serving child left by a hard-killed host, and stopped a hung one, so
tracing came back on its own after a crash (#2589). That cleanup is gone: it
signalled processes identified only by a PID record and a listener table,
which can name the wrong process (PID reuse, or a shared listening socket
attributed to one owner). After a hard kill, tracing stays disabled until the
operator stops the orphan and removes `phoenix.pid`. A graceful stop removes
the record, so ordinary restarts are unaffected. A Phoenix still serving the
legacy store is likewise never stopped automatically.

### After startup

The `/phoenix` proxy, the embed-session mint, the startup health wait and
`/health/detailed` forward or probe only while the spawned child (or a
descendant) holds a listening socket on exactly `127.0.0.1:<port>`. The child's
exit is seen on the next check, and a verdict for a running child is cached for
one second. If the check fails, the proxy returns `503` ("Phoenix not served by
this host") without contacting the port. Shutdown removes `phoenix.pid` only
when this host wrote it and it still names this host's child; a record another
host on the same store wrote over it stays. A stale record is likewise deleted
only while it is still the one judged stale; if it changed meanwhile, the spawn
is refused.

Kestrel withdraws the `OTEL_EXPORTER_OTLP_ENDPOINT` and
`KESTREL_OTEL_PROJECT` values it auto-wired, so agents started from then on do
not export to whatever holds the port, in three cases:

- supervision ends without a running child (a refused start or restart, after
  which nothing retries);
- setup, or the background supervision, fails with an unexpected error
  (nothing retries either);
- the startup budget (180 s) runs out without the child ever holding its port
  while the listener table names another holder of it (a lost bind race; the
  child can linger, for instance when only one of its ports failed). This
  check is fresh, never the cached verdict, and the child and its descendants
  never count as another holder.

A slow first boot with no other holder keeps the endpoint, so a late start
still traces agents started afterwards. A value the operator set, or changed
since, is never touched. If the operator supplied the endpoint, nothing is
withdrawn at all, not even the auto-wired project: the local collector's fate
does not change how traces are grouped on the operator's collector.

### Running two hosts on one machine

Give each host its own `KESTREL_HOME` (or `KESTREL_PHOENIX_WORKING_DIR`)
**and** its own `KESTREL_PHOENIX_PORT` and `KESTREL_PHOENIX_GRPC_PORT`, or
disable tracing on one with `KESTREL_PHOENIX_ENABLED=0`. Also make sure the
second host does not inherit an explicit `OTEL_EXPORTER_OTLP_ENDPOINT` from its
shell or `.env` files: Kestrel never changes an operator-supplied endpoint, so
these checks do not govern it.

### Limits

These checks do not give exclusive ownership of the endpoint.

- **Exporters hold a URL, not an owner.** Exporters are never re-checked;
  they connect to whatever holds the HTTP port.
  - *Before the child binds.* The endpoint is auto-wired in the host lifespan,
    before agents start and before the background start has spawned the
    child. That is deliberate: agents copy the environment when they are
    spawned. The window lasts from that point until the child binds, which is
    Phoenix's start-up time. It can run to tens of seconds on a first boot
    that creates the schema; no measurement was taken. A collector that binds
    the HTTP port inside it receives spans from every agent started in the
    meantime. The child then fails to bind, and withdrawal follows, but only
    for later spawns.
  - *After the child exits.* Nothing watches the child once the startup wait
    has returned. A collector that takes the port then receives spans from
    every process holding the endpoint, including the host's own tracer, which
    keeps the endpoint it was built with. Nothing withdraws it or restarts
    Phoenix until the host restarts.
  - *Withdrawal itself* edits this process's environment from the event loop.
    An agent spawn copying the environment on another thread at that moment is
    not synchronized with it.
- **What would close the exporter gap** (not implemented, design decision):
  route exports through an endpoint the host itself holds, such as an
  authenticated OTLP relay on the host's own port that forwards only while the
  child holds its port, so a lost collector means dropped spans, not leaked
  ones; or advertise the endpoint only once ownership is established, at the
  cost of untraced agents started earlier; or have the endpoint authenticate
  the collector (per-store TLS pinned by exporters), which needs Phoenix-side
  support confirmed. The conservative operator option today is
  `KESTREL_PHOENIX_ENABLED=0` (no local collector and no auto-wiring), or
  dedicated ports per host.
- **Check-to-connect.** Every check is followed by a separate connection.
  Between them the child can exit and another process bind the port, before
  the health probe, a proxied request, or within the one-second cache. "Not
  contacted" means "not contacted once a check has seen the change".
- **Shared listening sockets.** The check shows that the child holds a
  listening socket on the address. It does not show that no other process
  holds the same socket, for instance through descriptor passing.
- **What the bind probe proves.** Expected from kernel bind semantics, but not
  verified by a live run here. On Linux, a bind fails while any socket listens
  on the same port on that or the wildcard address, unless both opted into
  `SO_REUSEPORT`. On macOS and the BSDs, an exact-address bind fails without
  `SO_REUSEPORT`, but a loopback bind can coexist with a wildcard listener
  under `SO_REUSEADDR`, which is why the wildcard address is probed too. On
  Windows, `SO_EXCLUSIVEADDRUSE` is expected to refuse any existing binding.
  IPv6-only and dual-stack (`[::]`) holders are not probed.
- **Staleness without birth identity.** Where the kernel provides no birth
  identity (Windows, or a PID namespace whose `/proc` is not its own), a
  record whose PID was reused within the shared 0.05 s start-time tolerance
  looks like a live orphan and is refused. That fails closed: it never causes
  a signal or an adoption. The birth-identity check itself is never attempted
  there, because its absence probe, `os.kill(pid, 0)`, would terminate the
  process on Windows.
- **Per store.** Two hosts configured with the same trace store share one
  record.

For the proxy and health checks, a guarantee across the check-to-connect
window needs the same kind of change as the exporter gap above: the endpoint
authenticating the collector, or a listening socket the host creates and the
child inherits, so the port cannot change hands while the host lives. Neither
is implemented; both need Phoenix-side support to be confirmed first.

## Legacy source-checkout migration

Older releases wrote to `<project_dir>/phoenix`. On first startup with the new
default, Kestrel detects that store and restricts it in place before attempting
migration. Migration proceeds only when:

- no live PID is recorded in the legacy store; and
- the new destination does not already contain a separate store.

On one filesystem the secured directory is renamed atomically. Across
filesystems Kestrel copies a stopped store through a private staging directory,
validates the destination modes, publishes it, and removes the old copy only
after the destination succeeds.

If both old and new stores exist, Kestrel will not guess which SQLite history is
authoritative or merge live databases. Stop Kestrel, back up both directories,
inspect them through an operator-controlled process, move the non-authoritative
directory aside, and restart. If the legacy PID is still live, stop that process
before restarting. Kestrel never stops a Phoenix that serves the legacy store:
while one holds a configured port, the collision check above refuses the
boot and leaves the legacy store unmigrated. The startup error reports the
resolved paths and the exact reason tracing stayed disabled.

The repository `/phoenix/` ignore rule is defense in depth for old or manually
configured checkouts. Ignore rules do not establish privacy; the custody
preflight and child umask are the security controls.
