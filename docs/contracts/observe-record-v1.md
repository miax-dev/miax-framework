# Observability record v1

Every Roscoe component writes its records in this format: Core and other
Python hosts through `miax.observe.JsonFormatter`, the supervisor and the Swift
apps with their own writers. One JSON object per line (JSON Lines), UTF-8,
LF-terminated. The [JSON Schema](observe-record-v1.schema.json) describes one
record; the [fixtures](fixtures/observe-record-v1.jsonl) show records from each
component. Additive fields are allowed. Readers ignore fields they do not know.

| Field | Required | Meaning |
| --- | --- | --- |
| `time` | yes | UTC, RFC 3339 with milliseconds and `Z` |
| `level` | yes | `debug`, `info`, `warning` or `error` |
| `component` | yes | Writer: for example `core`, `supervisor`, `manager`, `session` |
| `logger` | yes | Python logger, Rust module path or Swift category |
| `event` | yes | Stable dotted name, for example `module.start`, `model.call`; `log` for an ordinary message |
| `message` | yes | Human-readable text. Never prompts, replies or tool data |
| `trace_id` | no | 32 lowercase hex characters (W3C trace context) |
| `span_id`, `parent_span_id` | no | 16 lowercase hex characters; a step and the step it belongs to |
| `link_trace_id` | no | The trace that caused this one, for background and delegated work |
| `request_id`, `context_id`, `agent_id`, `module` | no | Identifiers of the work, when known |
| `duration_ms` | no | On the record that ends a step |
| `error` | no | `{type, code?, message, stack?}` |
| `attributes` | no | Event-specific metadata (model, tokens, sizes, status, outcome) |

## Steps

A step (span) writes one record when it ends, with `event` set to the step
name, `duration_ms`, and `attributes.outcome` of `ok`, `error` or `cancelled`.
A failed result that did not raise carries `attributes.code`. A step that took
longer than its configured threshold carries `attributes.slow` and
`attributes.slow_threshold_ms` and is at least a warning.

Step names in use: `http.request`, `interaction.turn`, `agent.turn`,
`model.call`, `tool.call`, `module.start`, `module.stop`, `module.replace`,
`module.load`, `context.append`, `context.recall`.

## Content

Records are metadata. Writers redact likely secrets in every field. Prompts,
replies and tool arguments or results appear only in the separate content-debug
file, which uses the same format with `event` names `model.prompt`,
`model.reply`, `tool.arguments` and `tool.result`, and is never part of
ordinary logs, incident bundles or assistant-readable diagnostics.
