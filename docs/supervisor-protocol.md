# Supervisor control protocol

Status: initial protocol contract for the optional MIAX supervisor. It defines
the wire messages, not the supervisor's service installation or runtime policy.
The Rust types are in `supervisor/protocol`; clients in other languages use the
same JSON shapes.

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

Commands are `status`, `start`, `stop`, `restart`, `enable`, `disable`, and
`repair`. Every command except `status` is an operation. Install and update
commands will be added when their package contract is implemented.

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
`supervisor.version` is the supervisor's version.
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

Progress sequence numbers increase for each operation. A client that disconnects
does not cancel an accepted operation; it reconnects and sends
`get_operation` with the operation ID to retrieve its current state.

## Errors and duplicate requests

Errors use stable codes and safe messages: `protocol_mismatch`,
`invalid_request`, `unsupported_command`, `operation_not_found`,
`request_id_conflict`, `runtime_unavailable`, `runtime_disabled`, and
`internal_error`. A repeated request ID with the same
command refers to the same operation; reusing it for a different command
returns `request_id_conflict`, including when the original command was `status`.
Operation records must remain queryable for at least the lifetime of the
supervisor process. Durable journaling is a later
implementation concern. The runtime controller accepts work independently of
the client connection so a disconnect does not cancel an operation; clients can
reconnect and query it with `get_operation`.

## Rust client

`supervisor/client` (`miax-supervisor-client`) is an async (tokio) client for
this protocol. `SupervisorClient::connect(path)` opens the socket and completes
`hello` within a timeout; `status`, `start`, `stop`, `restart`, `enable`,
`disable`, and `repair` are convenience calls, and `request(command, params)`
sends any command by name so commands added to a newer supervisor need no
client change. When `params` is given it is sent as the request's `params`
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
are kept as JSON with a tolerant typed view (`Status::view`) of the runtime
and supervisor layers.
