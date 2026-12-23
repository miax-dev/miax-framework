# Observability conventions

How framework code records what it does, so a host can see health, timing and
failures without changing each component. The record format is the
[observability record contract](contracts/observe-record-v1.md).

## Who does what

- **Framework code produces records.** It creates loggers with
  `logging.getLogger(__name__)`, opens steps with `miax.observe.span` and never
  configures handlers, levels or files.
- **The host decides where records go.** It attaches handlers with
  `JsonFormatter(component)` and `ContextFilter()`, sets levels, sets slow-step
  thresholds with `set_slow_thresholds`, and switches content debug with
  `enable_content`. A host that does nothing gets Python's default: warnings
  and errors on standard error.

## Traces and steps

- One trace per thing that starts work: an HTTP request, a scheduled job, a
  supervisor command. Work it causes in the background (a delegated agent, a
  scheduled message, a report to a supervisor agent) starts its own trace with
  `link_trace_id` naming the origin.
- A step is `with span('name', **attributes)` or `async with`. It writes one
  record when it ends with the duration and outcome. Name steps with stable
  dotted names (`model.call`, `tool.call`). Keyword ids (`request_id`,
  `conversation_id`, `task_id`, `module`) apply to the step and the steps inside it.
- Trace context lives in context variables, so it follows `await`, new tasks
  and `asyncio.to_thread`. Work that crosses a queue carries it explicitly:
  a task captures the trace of the code that started it, and runs in it or,
  for background work, in a new trace linked to it. Across processes, use the W3C `traceparent` header
  (`traceparent()`, `parse_traceparent()`).
- Steps recorded by the framework: `module.start`, `module.stop`,
  `module.replace`, `task.run` (task id, kind, status), `tool.loop`,
  `model.call` (time to first token, tokens in and out, tokens per second),
  `tool.call` (tool, provider, result code) and `agent.run` (delegated agent).

## Errors

- **Expected failures are typed.** Raise an exception with a stable `code`
  attribute (for example `ProviderError`, `ToolError`, `ContextError`), or
  return a failed result. Record them once, without a stack: a step that fails
  without raising calls `step.fail(code)`.
- **Unexpected exceptions are caught only at boundaries**: a request, an agent
  turn, a tool call, a module start or stop, a background task. The boundary
  records the exception once with its stack and turns it into a failure the
  caller understands. Code between boundaries lets exceptions propagate.
- **Never swallow silently.** An `except Exception` that does not re-raise
  either records the error (`log.exception(..., extra={'event': ...})` or
  `step.fail(code, error)`) or is a documented, expected outcome.
- **Background tasks are guarded.** Create long-lived tasks with
  `miax.observe.create_task` or wrap them with `guard_task`, so an exception
  that ends the task is recorded instead of lost.

## Content

Records are metadata only: sizes, counts, ids, codes and durations. Messages
never include prompts, replies or tool data. Every field passes through a
redaction safety net for likely secrets, but code must not rely on it.
`miax.observe.content(event, **payload)` records content only when the host has
switched content debug on, to the non-propagating `miax.content` logger that a
host routes to a separate short-lived file.
