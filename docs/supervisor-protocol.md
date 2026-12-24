# Supervisor control protocol

Status: initial protocol contract for the optional MIAX supervisor. It defines
the wire messages, not the supervisor's service installation or runtime policy.
The Rust types are in `supervisor/protocol`; clients in other languages use the
same JSON shapes.
See the [v1.0 schema and shared fixture](contracts/supervisor-control-v1.md)
for language-neutral conformance tests.

## Framing and negotiation

Messages are UTF-8 JSON objects, one per line, terminated by LF. The client
starts each connection with `hello`. The supervisor selects a protocol version
only when the client's supported range includes it; otherwise it returns a
`protocol_mismatch` error and closes the connection.

```json
{"type":"hello","supported_versions":{"major":1,"minimum_minor":0,"maximum_minor":0}}
{"type":"hello_accepted","selected_version":{"major":1,"minor":0}}
```

Protocol major versions are incompatible. Minor versions are negotiated within
the same major version.

## Requests and responses

Every request has a client-generated UUID. Short requests receive a response;
lifecycle requests receive an operation ID and may emit progress until they
finish.

```json
{"type":"request","request_id":"00000000-0000-0000-0000-000000000001","command":"status"}
{"type":"response","request_id":"00000000-0000-0000-0000-000000000001","response":{"kind":"status","runtime":{"state":"running","pid":1234,"since":"2026-11-09T16:27:54Z","exit":null},"supervisor":{"lifecycle":"running","version":"0.1.0","recovery":null,"message":null}}}
```

Commands are `status`, `start`, `stop`, `restart`, `enable`, `disable`,
`repair`, and the [package commands](#packages) `list_packages`,
`check_updates`, `install`, `install_local_import`, `update`, `remove`, `rollback`, and `cancel_operation`. `status`,
`list_packages`, `check_updates`, and `cancel_operation` receive a response; every other command
is an operation.

A request may carry a `params` object. Commands without parameters ignore it;
a command whose parameters are missing or malformed is rejected with
`invalid_request`. The `params` take part in duplicate detection: the same
request ID with different parameters is a `request_id_conflict`.

```json
{"type":"request","request_id":"00000000-0000-0000-0000-000000000004","command":"install","params":{"packages":[{"id":"voice-model","version":"1.2.0"}]}}
```

## Runtime and supervisor lifecycle

Status reports two layers. `runtime` describes the managed process:

| `runtime.state` | Meaning |
| --- | --- |
| `stopped` | No process is running. |
| `starting` | The process was spawned and readiness is being checked. |
| `running` | The process passed its readiness check. |
| `stopping` | The supervisor asked the process to stop and is waiting for it. |
| `failed` | The last process crashed, exited before readiness, or never became ready. |

`runtime.pid` is set while a process exists; `runtime.since` is the RFC 3339 UTC
time of the last state change. `runtime.exit` describes the most recent exit:
`{"code": n|null, "signal": n|null, "requested": bool, "at": rfc3339}`.
`requested` distinguishes a stop the supervisor asked for from a crash.

`supervisor` describes the policy the supervisor applies to the runtime:

| `supervisor.lifecycle` | Meaning |
| --- | --- |
| `running` | The runtime should run; it is starting or running. |
| `paused` | A client sent `stop`. The runtime stays stopped until `start`, `restart`, or the next supervisor launch. |
| `stopped` | Nobody asked for the runtime (autostart off) or the supervisor is shutting down. |
| `disabled` | Persistently off across supervisor restarts and reboots until `enable`. |
| `recovering` | The runtime failed; the supervisor waits and restarts it with increasing delays. |
| `needs_repair` | Consecutive failures exceeded the recovery limit; automatic recovery stopped. |

`supervisor.recovery` is `{"attempt": n, "next_attempt_at": rfc3339|null}` while
there are consecutive failures (otherwise `null`). `attempt` is the number of
consecutive failures; `next_attempt_at` is set while `recovering`.
`supervisor.message` is a short safe explanation, such as the failure reason.
`supervisor.version` is the running supervisor binary's product version.
Standalone MIAX builds use the supervisor crate version; products may set
`ROSCOE_SUPERVISOR_VERSION` at build time so this field matches their package
version.
`supervisor.launched_by_launcher` (default `false`) is `true` when
`miax-launcher` started the supervisor, so it can switch to another installed
supervisor version (see [launcher and self-update](supervisor.md#launcher-and-self-update)).

Lifecycle commands:

- `start`: start the runtime if it is not running. From `recovering` it retries
  immediately; from `needs_repair` it behaves like `repair`. Rejected with
  `runtime_disabled` while disabled.
- `stop`: stop the runtime and enter `paused` (or stay `disabled` /
  `needs_repair`). A `stop` or `disable` received while a start is waiting for
  readiness interrupts that start.
- `restart`: stop, then start. Rejected with `runtime_disabled` while disabled.
- `enable`: clear the persisted disabled flag; the runtime starts when the
  application configured autostart, otherwise the lifecycle becomes `stopped`.
- `disable`: persist the disabled flag, stop the runtime, and enter `disabled`.
- `repair`: reset the consecutive-failure count, clear `needs_repair`, and start
  the runtime. Rejected with `runtime_disabled` while disabled.

A start succeeds when the runtime passes its readiness check. A failed start
(spawn error, exit before readiness, readiness timeout) fails the operation and
counts as a failure: the supervisor enters `recovering` and retries after an
increasing delay, or `needs_repair` once the configured number of recovery
attempts is exhausted. A crash of a running runtime is handled the same way.
The consecutive-failure count is persisted so a supervisor restart within the
same machine boot keeps it; it resets after the runtime stays up for the
configured stable period, after `repair`, and on a fresh machine boot.

The Unix-domain-socket server is in `supervisor/server`. The application
provides a runtime controller and a peer-authorization policy; MIAX obtains
the connecting process's user and group IDs but does not choose which identities
the application trusts. The application also selects the socket file mode.
The server takes a process-wide lock for the socket path and removes a stale
socket only after acquiring that lock.

```json
{"type":"request","request_id":"00000000-0000-0000-0000-000000000002","command":"start"}
{"type":"request_accepted","request_id":"00000000-0000-0000-0000-000000000002","operation_id":"00000000-0000-0000-0000-000000000003"}
{"type":"operation_progress","operation_id":"00000000-0000-0000-0000-000000000003","sequence":1,"state":"running","percentage":50,"message":"Starting runtime"}
{"type":"operation_finished","operation_id":"00000000-0000-0000-0000-000000000003","result":{"outcome":"succeeded","runtime":{"state":"running","pid":1234,"since":"2026-11-09T16:27:54Z","exit":null}}}
```

After `request_accepted` the server pushes `operation_progress` frames to the
connection that started the operation whenever its sequence increases, and an
`operation_finished` frame once it has a result. Pushed frames can arrive
between a request and its response; clients match responses by `request_id`.
Progress sequence numbers increase for each operation, and intermediate
progress may be coalesced. A client that disconnects does not cancel an
accepted operation; it reconnects and sends `get_operation` with the operation
ID to retrieve its current state. Pushes are not resumed on the new
connection.

## Packages

Package commands are available when the supervisor has a `[packages]`
configuration (see [package catalog](package-catalog.md)); otherwise they fail
with `packages_not_configured`. Package kinds are `runtime`, `module`,
`plugin`, `model`, `resource`, and `supervisor`; selections are `mandatory`,
`essential`, and `optional`.

| Command | `params` | Result |
| --- | --- | --- |
| `list_packages` | none | response `packages` |
| `check_updates` | `{"channel"?: string}` | response `updates` |
| `install` | `{"packages": [{"id": string, "version"?: string}], "channel"?: string}` | operation |
| `install_local_import` | `{"source": string, "bundle_sha256": string, "packages": [{"id": string, "version"?: string}], "channel"?: string}` | operation |
| `update` | `{"packages"?: [string], "channel"?: string}` | operation |
| `remove` | `{"id": string}` | operation |
| `rollback` | `{"id": string}` | operation |
| `cancel_operation` | `{"id": operation UUID}` | response `operation_cancel_requested` |

- `list_packages` classifies every installed or catalog-known package without
  network access: `{"kind":"packages","packages":[{id, name, kind, selection,
  state, installed_version, previous_version, installed_at, reason,
  available_version}], "catalog": {sequence, channel, expires_at}|null}`.
  `state` is `absent`, `installed`, `incompatible` (installed but unusable with
  this supervisor or target; `reason` says why), or `damaged` (files missing or
  changed). `available_version` is the newest version on the configured
  channel in the last accepted catalog.
- `check_updates` fetches and verifies the catalog and returns the updates of
  installed packages (plus missing mandatory packages): `{"kind":"updates",
  "channel", "catalog_sequence", "checked_at", "updates": [{id, name, kind,
  action, from_version, version, download_bytes}], "download_bytes"}`.
  `action` is `install`, `update`, `downgrade`, or `reinstall`. Nothing is
  installed. Supervisor versions the launcher recorded as failed are left out.
- `install` installs the listed packages and their dependencies on the channel
  (the configured one by default). `version` is a semantic-version
  requirement; a plain version such as `"1.2.0"` means exactly that version.
  The newest compatible version is used when it is omitted. Requesting a
  damaged package reinstalls it.
- `install_local_import` installs only from the named, configured local import
  source. `bundle_sha256` must match the exact selected `bundle.json`; a
  missing source or package, changed bundle, or conflicting namespace is an
  error, not a fallback. The host owns source verification and user consent.
  This separate command cannot be mistaken for an ordinary `install` by an
  older supervisor. A client may supply a non-nil `operation_id` UUID and retain
  it before submission. The supervisor uses that ID and rejects an ID already
  associated with a retained package operation or a current runtime operation.
  If the acceptance response is lost, the client can query the chosen ID
  without reissuing the import. `operation_not_found` does not prove that an
  in-flight request was not accepted; do not blindly retry it. Package receipts
  are bounded, as described below, and older supervisors reject the additional
  field rather than ignoring it.
- `update` updates the named packages, or every installed package when
  `packages` is omitted. Without `packages`, supervisor versions the launcher
  recorded as failed are skipped; naming the supervisor package retries them.
- `remove` removes an optional or essential package nothing depends on. The
  runtime package, supervisor packages, and mandatory packages are refused
  with `dependency_conflict`.
- `rollback` switches a package back to its previous installed version.
- `cancel_operation` asks an active install, local import or update to stop
  downloading/copying or discard staged files before activation. It does not interrupt activation, health checks,
  rollback or a supervisor handover. The response includes `operation_id` and
  confirms the request, not completion; follow `get_operation` for the final
  result. Cancellation is a failed result with code `operation_cancelled`.
  Previously committed steps remain installed; package batches are not atomic.

Package operations run one at a time; another package operation is rejected
with `package_busy`. A failed download, verification, or catalog check never
touches installed packages or the running runtime. When the package being
activated is the supervisor's runtime package, the runtime is stopped, the new
version is activated, and the runtime must become ready again; otherwise the
activation is rolled back and the previous version is started. Runtime
`start`, `restart`, `repair`, and `enable` are rejected with `package_busy`
while that happens. Activating a `supervisor` package under `miax-launcher`
persists a handover receipt before closing the control connection. The operation
remains running until the next supervisor confirms the expected version; a
launcher rollback produces a failed result. Clients reconnect and follow the
same operation ID rather than issuing the change again (see
[launcher and self-update](supervisor.md#launcher-and-self-update)).

A successful package operation result adds the changed packages:
`{"outcome":"succeeded","runtime":{...},"packages":[{...}]}`.

`status` carries an optional `packages` layer when packages are configured:
`{"updates_available": n|null, "last_check_at": rfc3339|null, "last_error":
{code, message}|null, "busy": operation_id?}`. It is updated by
`check_updates`, by the optional periodic check, and after package
operations.

## Errors and duplicate requests

Errors use stable codes and safe messages: `protocol_mismatch`,
`invalid_request`, `unsupported_command`, `operation_not_found`,
`request_id_conflict`, `runtime_unavailable`, `runtime_disabled`,
`internal_error`, and for packages `catalog_unavailable` (the catalog could
not be fetched), `catalog_invalid` (signature, structure, expiry, or rollback
check failed), `package_not_found`, `dependency_conflict`, `package_busy`,
`packages_not_configured`, and `package_operation_failed` (download,
verification, unpacking, or activation failed; installed packages are
unchanged or restored for the failing step), and `operation_cancelled`.
A repeated request ID with the same
command refers to the same operation; reusing it for a different command
returns `request_id_conflict`, including when the original command was `status`.
Operation records remain queryable for the lifetime of the supervisor process.
The package controller additionally persists accepted requests and terminal
receipts across restarts, retaining the newest 128 receipts on disk. Interrupted
non-handover operations are explicitly failed after package-journal recovery,
not replayed or inferred successful from installed versions. Lifecycle operation
records and request-ID duplicate detection remain process-local.
The runtime controller accepts work independently of
the client connection so a disconnect does not cancel an operation; clients can
reconnect and query it with `get_operation`.

## Rust client

`supervisor/client` (`miax-supervisor-client`) is an async (tokio) client for
this protocol. `SupervisorClient::connect(path)` opens the socket and completes
`hello` within a timeout; `status`, `start`, `stop`, `restart`, `enable`,
`disable`, `repair`, `list_packages`, `check_updates`, `install`, `update`,
`remove`, `rollback`, and `cancel_operation` are convenience calls, and `request(command, params)`
sends any command by name so commands added to a newer supervisor need no
client change, including `install_local_import`. When `params` is given it is sent as the request's `params`
member.

Lifecycle commands return an `Operation` handle that yields progress in
increasing sequence order and then the final result. The handle uses pushed
`operation_progress`/`operation_finished` messages when the supervisor sends
them and otherwise polls `get_operation`. After a dropped connection the client
reconnects with exponential backoff, re-sends an unanswered request with the
same request ID, and resumes operations with `get_operation` without
re-issuing the command. `resume_operation(operation_id)` continues an operation
accepted earlier.

`ClientError` separates a supervisor that is not running, permission denied
(including a connection closed before `hello_accepted`, which is how the
server rejects unauthorized peers), protocol incompatibility, remote errors
with their code and message, timeouts, and a lost connection. Status results
are kept as JSON with a tolerant typed view (`Status::view`) of the runtime,
supervisor, and packages layers.
