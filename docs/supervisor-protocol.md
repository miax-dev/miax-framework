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
{"type":"response","request_id":"00000000-0000-0000-0000-000000000001","response":{"kind":"status","runtime":{"state":"running","process_id":1234,"last_exit_code":null}}}
```

The initial lifecycle commands are `status`, `start`, `stop`, and `restart`.
Install and update commands will be added when their package contract is
implemented.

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
{"type":"operation_finished","operation_id":"00000000-0000-0000-0000-000000000003","result":{"outcome":"succeeded","runtime":{"state":"running","process_id":1234,"last_exit_code":null}}}
```

Progress sequence numbers increase for each operation. A client that disconnects
does not cancel an accepted operation; it reconnects and sends
`get_operation` with the operation ID to retrieve its current state.

## Errors and duplicate requests

Errors use stable codes and safe messages. A repeated request ID with the same
command refers to the same operation; reusing it for a different command
returns `request_id_conflict`, including when the original command was `status`.
Operation records must remain queryable for at least the lifetime of the
supervisor process. Durable journaling is a later
implementation concern. The runtime controller accepts work independently of
the client connection so a disconnect does not cancel an operation; clients can
reconnect and query it with `get_operation`.
