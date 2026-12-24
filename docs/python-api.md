# Python API reference

Implemented Python contracts, examples and resource-lifetime rules. See the
[root README](../README.md) for setup and the
[framework architecture](framework-architecture.md) for ownership and design.

## Identity

`miax.identity.Identity` is an immutable, hashable value that names a component
instance: a module, an inference request, an event subscription, a tool or a
call. `Identity.new()` wraps a random UUID; `Identity('miax.neural')` wraps a
caller-chosen name of 1-256 characters without surrounding whitespace.
`.uuid` returns the wrapped UUID or `None`. `str(identity)` is the form that
crosses a storage, log or wire boundary. An identity equals only another
`Identity` with the same text. Creating one needs no registry and no shared
state; the object that owns a lifecycle owns its state.

`IdentityRegistry` is optional. Use it only for identities that must be
tracked, saved or linked. `record(identity, type_id)` tracks an existing
identity under a `name/N` type (recording it again with the same type
succeeds; another type is a `conflict`), and `issue(type_id)` is
`record(Identity.new(), type_id)`. `resolve` accepts an `Identity` or its text
and returns a `Record` for both active and retired identities. `records`
filters by type and state. `retire` is idempotent and does not cascade.
`forget` deletes the record and its relations. `relate`, `unrelate` and
`related` manage named links (`[a-z][a-z0-9_.-]*`). The registry grants no
permissions.

`IdentityRegistry()` keeps records in memory. `IdentityRegistry(path)` owns
that SQLite file exclusively until `close` (it is also a context manager); a
second open raises `IdentityError` (`in_use`). Each change commits before
memory changes, so a failed write leaves both unchanged. Error codes are
`invalid_type`, `invalid_relation`, `unknown_identity`, `conflict`, `in_use`
and `closed`.

## Observability

`miax.observe` records what components do in the shared
[record format](contracts/observe-record-v1.md). See the
[conventions](observability.md) for traces, errors and content.

```python
import logging
from miax import observe

log = logging.getLogger(__name__)

async with observe.span('index.build', module='docs', files=12) as step:
    built = await build()
    step.set(entries=len(built))
```

`span(name, *, level=INFO, logger=None, new_trace=False, link=None, parent=...,
**attributes)` opens a step under the current one, or a new trace when there is
none. On exit it writes one record with `duration_ms` and
`attributes.outcome` (`ok`, `error`, `cancelled`). An exception is recorded
and re-raised: one with a string `code` is an expected failure, recorded as a
warning without its stack; any other is an error with its stack. `step.set(**attributes)` adds
metadata; `step.fail(code, error=None)` marks a failure that did not raise;
`step.cancel()` marks cancellation. `new_trace=True` with `link=context` starts
a linked trace for background work; `parent=context` continues a captured
context, and `parent=None` starts a new trace. Keyword ids `request_id`,
`conversation_id`, `task_id` and `module` apply to the step and the steps inside it.

`current()` returns the `TraceContext` (`trace_id`, `span_id`,
`parent_span_id`, `link_trace_id`, `ids`) and `use(context)` runs a block in a
captured one. `bind(**ids)` adds ids without a step. `traceparent()` and
`parse_traceparent(header)` convert to and from the W3C header.

Host functions: `JsonFormatter(component)` formats records; `ContextFilter()`
captures trace context when a record is created and must be attached to a
handler that hands records to another thread (for example `QueueHandler`).
`record_fields(record, component)` returns the record as a dictionary and
`redact(value)` applies the secret-redaction safety net.
`set_slow_thresholds({'model.call': 30})` makes longer steps warnings.
`enable_content(True)` lets `content(event, **payload)` write prompts, replies
and tool data to the `miax.content` logger, which does not propagate; the host
routes it to a separate file and sets its level to `DEBUG`.

`create_task(coroutine, name=...)` and `guard_task(task)` record an exception
that ends a background task as `task.failed`; cancellation is not a failure.

## Core

Core owns the contract registry and constructs a `ModuleManager` as
`core.modules`. The host adds, looks up, starts, stops, and replaces modules
on the manager. Core does not forward those calls. The manager holds the module
entries and the composition state (`stopped`, `starting`, `ready`,
`stopping`). It is not a module. The host-chosen module id is the module's only
identifier: `core.modules.module('miax.neural')` looks it up and
`ModuleContext.identity` is `Identity(module_id)`. On stop, the manager
releases that module's contract registrations and subscriptions.
Before stopping any module, the manager calls each started module's optional
`prepare_stop()` in reverse start order. If preparation fails, no module is
released or stopped; the error propagates and the host may retry `stop()`.

While the manager is ready, `add(module)` registers an instance and
`await start_module(id)` starts it. `await stop_module(id)` stops just that
module, and `remove(id)` removes it after stopping. `await restart_module(id,
replacement=new_module)` stops and starts that ID with a host-supplied new
instance; omit `replacement` only when the existing module can be restarted
after `stop()`. A replacement must have the same ID. Engines closed on stop
may require a fresh instance. This is not a seamless handover: the old contract
is withdrawn before the new one appears, and failure to start the replacement
is reported without restoring the old instance.

`await replace_module(id, replacement)` unloads the current instance only after
the replacement has started and registered the same contracts. The replacement
must be a different instance with the same module ID and the same provided
contract IDs. `first()` keeps returning the current implementation while the
replacement starts. Subscribers then see the new registration and, only after
that start succeeds, removal of the current implementation. If start fails,
including when a provided contract was not registered, registrations made by
the replacement are withdrawn, the current instance is not stopped, and it
remains the module for that ID. A module whose `in_use()` is true raises
`CoreError('module_busy')` before the replacement starts. `in_use` may be
omitted and defaults to idle; it may be synchronous or asynchronous. The caller
retries when the module is idle. Consumers are not stopped or rebound. If the
previous instance then fails to stop, the replacement is already current.

Contract subscribers receive removal and addition notifications. Other modules
are not automatically stopped, restarted or rebound; their owners decide how
to handle unavailability and reconnection. A module's declared `requires`
must be present when it starts, not continuously thereafter. Individual
startup failure leaves other modules running. Lifecycle operations cannot
overlap; a conflicting operation raises `CoreError('lifecycle_busy')`.
A module that is in use raises `CoreError('module_busy')` from `replace_module`.
Package discovery/loading and automatic replacement policies are not provided.

When an Event Engine is provided under `miax.event/1`, the manager registers
`miax.core.module.state/1` (registrar `Identity('miax.core.modules')`) and
publishes subsequent module state changes: `starting`, `active`, `failed`,
`stopping`, and `stopped`. The payload is `{"module": id, "state": state,
"error": message or None}`. Changes before the Event Engine is available are
not replayed. A publication failure is logged and never changes the lifecycle.
To observe from the first transition, attach a host-owned engine and subscribe
before startup:

```python
from miax.core import Core
from miax.event import EventEngine
from miax.event.module import EventEngineModule
from miax.identity import Identity

core = Core()
events = EventEngine()
core.modules.attach_event_engine(events)  # registers the event type
subscription = events.subscribe("miax.core.module.state/1", subscriber=Identity("observer"))
core.modules.add(EventEngineModule(events, close_on_stop=False))
await core.modules.start()
await core.modules.stop()
core.modules.detach_event_engine(events)
events.close()  # the host owns this engine
```

An attached engine need not be a module. When the same engine is also provided
under the contract, it receives each event only once. Attachment does not
transfer ownership or close the engine; `close_on_stop=False` keeps the
module from closing a host-owned engine before the final transition.
With no attached or provided engine, nothing is published.

Each inference handle's `id` is a new `Identity`.
`InferenceSnapshot.request_id` and `InferenceDelta.request_id` carry it.
Upstream provider request IDs stay provider strings.

```python
from miax.core import Core
from miax.neural import NeuralEngine
from miax.neural.module import NeuralEngineModule

engine = NeuralEngine()
core = Core()
core.modules.add(NeuralEngineModule(engine))
await core.modules.start()
```

## Event Engine

`miax.event.EventEngine` accepts events and leaves each one on the matching
subscription's queue. It does not call a subscriber handler, and it does not
wait for `pull`. Publishing needs no running event loop. The engine is
optional. Core does not construct it. The host adds `EventEngineModule`, which
provides `miax.event/1` (`EVENT_ENGINE`), through `core.modules`.

An event type uses the `name/N` grammar. `register_type(type_id,
registrar=identity)` records the type and its registrar. Registering the same
definition again succeeds. A different registrar raises `EventError`
(`conflict`). Delivery matches the type exactly. There is no type hierarchy
and no prefix filter.

An `Event` carries its type, schema version `1`, a JSON-compatible payload,
and an origin `Identity`. The payload is copied for each subscription and
cannot hold live objects. Tuples, non-string keys, non-finite numbers, and
identities are refused.

`subscribe(type_id, subscriber=identity)` returns a `Subscription` with its
own new `identity`, plus `subscriber`, `type_id` and `active`.
`engine.subscriptions(type_id=None)` lists the active ones. The subscription
owns its lifecycle. `cancel` is idempotent, removes it from the engine, and
wakes a waiting `receive`. Events already accepted remain available to `pull`.

Each subscription has its own bounded queue, 64 events by default
(`queue_size`). `publish` returns when every matching active subscription has
accepted the event. A full queue is cleared, one lag marker is left, and that
subscription ends. Other subscribers still receive the event, and the
publisher is not failed. The owner subscribes again to continue. `pull`
returns the next event, or `None` when the queue is empty, including after the
subscription has ended. The lag marker raises `EventError` (`lagged`).
`receive` waits for the next event on a running loop. Once the queue is empty
it raises `cancelled` after `cancel` and `closed` after the engine closes.

`close` stops new registration, subscription, and publication, and ends
subscriptions that are still open. Stopping `EventEngineModule` closes the
engine.

`EventError` codes are `invalid_type`, `unknown_type`, `conflict`,
`invalid_event`, `cancelled`, `lagged`, and `closed`.

`watch(listener)` calls the listener with a copy of every published event, of
any type, during `publish`; it returns a function that stops watching. It is for
logging and diagnostics. A failing watcher is logged and never affects delivery.

Neural observation stays on the request handle. This engine does not carry
inference events. It has no daemon, callback, acknowledgement, retry, replay,
or cross-process transport.

```python
from miax.core import Core
from miax.event import Event, EventEngine
from miax.event.module import EventEngineModule
from miax.identity import Identity

engine = EventEngine()
core = Core()
core.modules.add(EventEngineModule(engine))
await core.modules.start()
sensor = Identity('app.sensor')
engine.register_type('sensor.reading/1', registrar=sensor)
subscription = engine.subscribe('sensor.reading/1', subscriber=sensor)
engine.publish(Event('sensor.reading/1', {'value': 1}, sensor))
reading = subscription.pull()
```

## Tool Engine

The Neural Engine talks to models; it does not invoke tools. The Tool Engine
runs tools and owns the tool loop: the model answers, every tool it asks for
runs, the results go back, and this repeats until the model replies. The caller
supplies the model and the messages and keeps the conversation; the loop keeps
nothing between calls. `Message`, `ToolSpec`, and `ToolCall` live in
`miax.neural.text.messages`.

```python
from miax.neural import ModelChoice, NeuralModel
from miax.neural.text.messages import Message
from miax.tools import ToolInvocationContext, ToolOffer

model = NeuralModel(neural_engine, ModelChoice('ollama', 'qwen3:8b'))
context = ToolInvocationContext(task_id='reply-1', conversation_id='chat:1', request_id='r1')
async for event in tool_engine.converse(model, [Message('system', 'You are Roscoe.'),
                                                Message('user', 'What time is it?')],
                                        offer=ToolOffer(exclude=frozenset({'delegate'})), context=context):
    if event.kind == 'delta':
        print(event.data['text'], end='')
```

`ModelChoice(connection, model, settings)` names a model on a configured
connection. `NeuralModel(engine, choice).generate(messages, tools)` submits a
`TextGeneration` and returns its request handle; an unknown connection raises
`ProviderError('unknown_connection')`. Any object with that `generate` method
can be passed as the model.

`converse` yields `LoopEvent`s: `delta` (streamed text), `message` (each
assistant message, with `final`), `tool_call`, `tool_result` (with `code`,
`is_error` and `content`), `limit`, and last `finished` with the reply `text`,
`steps`, whether it `stopped` at the limit, and the `messages` it added
(assistant and tool turns) for the caller to keep. After `max_steps` model calls
(24 by default) it awaits `on_limit(steps)`; true allows as many more, and
without it or on false the loop finishes with `stopped`. Cancelling the
iteration cancels the model request.

`ToolOffer(providers=None, exclude=frozenset(), allow=None)` selects the tools
offered; `engine.offer(offer)` returns them as `OfferedTools` with model-facing
`specs`, the selected providers' `guidance` (added to the system message) and
the route from each exposed name to its tool and provider. A name two providers
register is exposed as `provider__name`. Calls run through `invoke` with the
caller's `ToolInvocationContext`. `tidy(messages)` keeps tool calls paired with
their results and merges adjacent user turns; the loop applies it.

`ToolEngine.specs()` reads the tools already registered with the engine. It
does not ask providers again. A host may also run one tool directly with
`await engine.invoke(name, arguments, provider=None, context=None)`.

`ToolEngineModule` provides `miax.tools/1` (`TOOL_ENGINE`). Tools reach it in
two ways. Plugins are standalone providers the Tool Engine owns, such as file,
process or web tools: pass them as `ToolEngineModule(plugins=[...])`, or use
`add_plugin` and `await remove_plugin(...)` while it runs. Plugins are not
modules; the engine registers them on start and calls their `aclose()`, if
any, on stop or removal. A module that owns state exposes tools on that state
by contributing `miax.tools.provider/1` (`TOOL_PROVIDER`), for example
`AgentsModule` (delegation tools). The Tool Engine subscribes to that contribution and removes the
tools when the owner stops; the module manager only routes it. Each accepted tool gets a new
`Identity`. A tool name is 1-64 characters of letters, digits, `_`, and `-`.
When a module is replaced, its successor's provider takes over the same id; a provider id that a different module owns still conflicts. A tool is keyed by provider id and name, so two providers may offer the same
name. A tool identity is minted separately.

`RegisteredTool` is immutable. `parameters`, `output`, and `definition` return
copies, so changing what `specs()` returned cannot change validation or
execution.

The stored definition holds the description, input schema, optional output
schema, and hints. Hints are `read_only`, `destructive`, `idempotent`, and
`open_world`. They are data. The engine does not treat them as permission.
`miax.tools.system.system_tools()` offers `get_current_time`, marked read-only.
`NativeTools` hosts in-process functions, synchronous or asynchronous.

Providers may expose optional `guidance: str`. `NativeTools` and `ScopedTools`
accept it as a keyword argument; merged scoped providers preserve their guidance.
`ToolEngine.guidance(provider_ids)` returns the selected providers' text. The
tool loop supplies only guidance for providers with tools actually offered,
including after provider removal. Guidance is not permission.

`FolderTrust(home, store=..., ownership_store=...)` separates folder access
from ownership. The host-selected home is allocated to the agent. Other
worktrees and exact branch refs require records created by `create_worktree`;
prefixes and directory suffixes grant nothing. Records bind repository and
worktree identities and the branch's creation reflog. Missing or changed
evidence, switching to an unowned branch, or branch rename/recreation invalidates
the corresponding authority. A malformed store fails explicitly. The default
ownership store sits beside the folder-trust store and ordinary tools cannot
modify it.

`file_tools` supplies `create_worktree(repository, path, branch, start)` and
`push_owned_branch(repository, branch, remote)`. Creation requires allowed
folder access and cannot claim an existing branch. First publication uses an
absent-ref lease and must actually create the remote branch; an existing branch
at the same commit does not count. Later managed publications use the recorded
remote URL and commit lease. Direct shell pushes require an explicit configured
remote and destination ref with recorded ownership; configuration overrides,
implicit destinations and broad refspecs require confirmation. These checks
are not an OS sandbox and cannot observe a remote ref's entire lifecycle.

`miax.tools.approval.ApprovalLedger` is a separate host-facing mechanism:
`propose(action, ttl=...)`, `decide(id, action, approve=...)`, and
`consume(id, action)`. Actions are immutable JSON, requests expire, and grants
are consumed before execution. The ledger is bounded and process-local.
Authentication, conversation interpretation, persistent trust and presentation
belong to the host; caller role labels are not authorization.

The same provider may register the same name and definition again, and that
identity stays. A changed definition gets a new identity. `refresh` re-reads
one provider: new names are added, removed names are dropped, and existing
tools keep their position in `specs()`. A provider id must be a non-empty
string. Adding a different provider object with an id already in use raises
`ToolError('conflict')`. `add_provider` and `refresh` return the refused
definitions as `ToolRefusal`s; `engine.refusals` keeps the latest per provider.
Providers can be added, refreshed, and removed at runtime directly through the
engine; they do not have to be modules or load at framework startup.
`engine.provider_failures` exposes the provider object, id, error code and
message for failed registrations or listings. A listing failure withdraws that
provider's previously advertised tools; other providers continue to work.
Retry with `add_provider(provider)` or, for an already added provider,
`refresh(provider)`. A successful retry or removal clears that failure.
Module discovery reports provider errors without failing the composition.

Schemas are checked by a `SchemaValidator` (`check_schema(schema)` returns a
refusal message or `None`; `errors(schema, value)` returns argument errors).
Pass one as `ToolEngine(validator=...)` to use a full JSON Schema library. The
default `BasicSchemaValidator` enforces `type` (`string`, `number`, `integer`,
`boolean`, `array`, `object`), `properties`, `required`, `enum`, boolean
`additionalProperties`, `items`, and the numeric bounds `minimum`, `maximum`,
`exclusiveMinimum`, and `exclusiveMaximum`. It allows the annotations `description`,
`title`, `default`, `examples`, `$comment`, and `deprecated`. Any other keyword,
such as `pattern` or `$ref`, is refused rather than silently
ignored. `ToolRefusal.code` is `invalid_name` or `invalid_schema`.

`invoke(name, arguments, *, provider=None, context=None)` finds the tool by name. If more
than one provider offers that name, the result is `ambiguous_tool` unless
`provider` selects one. The arguments must be a JSON object; the engine takes a
detached copy before validation, gives the gate its own copy, and passes the
function another, so neither the caller nor the gate can change validated
arguments. A missing required
field, a wrong type, or an unexpected field when `additionalProperties` is
false becomes `invalid_arguments` and does not call the function or the gate.
The host may set `engine.gate` to a function of `(tool, arguments, call)`.
Return `True` to run the tool. Any other result is `denied` and does not call
the function. With no gate, calling `invoke` is the host's decision. The
engine does not open a dialog. If the provider refreshes or is removed while
the gate is pending so the approved tool is no longer the registered one, the
result is `changed` and the function does not run.

The host may also set `engine.context_gate` to
`(tool, arguments, call, context)`. When both gates are set, both must allow
the call. `ToolInvocationContext` carries caller and request IDs, input
messages with available interface/device labels, and optional in-process scope
handles. These values come from the host, not tool arguments; they describe
provenance and do not by themselves establish permission. A provider may
implement `invoke_with_context(name, arguments, context)` to receive them.
Ordinary providers continue to implement `invoke(name, arguments)`.
`ScopedTools` implements the contextual provider interface and requires a
caller context when invoked through the engine. A host may still call its
underlying services directly without the Tool Engine.

Every attempt on a known tool gets its own call `Identity`, which the
`ToolResult` carries, including denial, invalid arguments, timeout, and a tool
exception. `ToolResult.tool` holds the identity of the tool that was checked.
An unknown or ambiguous name returns without a call identity. Timeout
defaults to 30 seconds (`timeout`) and result text to 16,000 characters
(`max_result`).

`ToolResult.code` is `ok`, `unknown_tool`, `ambiguous_tool`,
`invalid_arguments`, `denied`, `changed`, `timed_out`, `failed`, or
`unavailable`. `is_error` is false only for `ok`. Ordinary failures
stay results and are not raised. `ToolResult(message, True)` remains a failure
when the caller does not choose a code.

`await engine.aclose()` rejects new calls with `unavailable` and waits for
accepted calls, including gates, for `shutdown_timeout` seconds (default 30).
It then cancels remaining calls and waits up to `cancellation_timeout`
seconds (default 5) for cleanup. If calls ignore cancellation, it raises
`ToolError('shutdown_timeout')`, leaving provider resources in place so the
host can resolve the problem and retry. Cancellation cannot undo tool side
effects or interrupt synchronous code blocking the event loop.
`engine.open()` allows calls again after draining. The module
manager drains the Tool Engine before stopping any provider modules, regardless
of their start order. Hosts managing providers directly must keep their
resources alive until their calls finish; removing a provider while a gate is
waiting causes that call to return `changed`.

No MCP client is included. A later adapter implements the provider protocol:
list tools, invoke one by name, and map content plus an error flag onto
`ToolResult`. Remote annotations stay untrusted data. The tool engine does not
publish events. A host that wants a call event can publish it from the result.

```python
from miax.core import Core
from miax.tools import (
    NativeTools, ToolDefinition, ToolEngine, ToolEngineModule, ToolHints,
)

def echo(text: str) -> str:
    return text

tools = NativeTools("app.tools")
tools.add(ToolDefinition(
    "echo", "Repeat text",
    {"type": "object", "properties": {"text": {"type": "string"}},
     "required": ["text"], "additionalProperties": False},
    hints=ToolHints(read_only=True),
), echo)
engine = ToolEngine()
engine.gate = lambda tool, arguments, call: tool.definition.hints.read_only
core = Core()
core.modules.add(ToolEngineModule(engine, plugins=[tools]))
await core.modules.start()
offered = [(tool.name, tool.description, tool.parameters) for tool in engine.specs()]
result = await engine.invoke("echo", {"text": "hi"})
```

`ToolError` codes for refused engine operations include `invalid_provider`,
`conflict`, `unknown_provider`, `failed`, `busy`, and `shutdown_timeout`. A refused definition is a `ToolRefusal`, not a raised
`ToolError`.

## Speech and audio

`miax.audio` provides `AudioClip`, `PreparedAudio`, `FFmpegAudioProcessor` and
the optional worker-based `PyAVAudioProcessor`.
Audio preparation is separate from transcription, synthesis, capture and playback.
Piper and whisper.cpp implement the Neural speech provider contracts directly.
Pass configured executable and model paths; discovery neither starts a worker
nor installs a model. Whisper uses the optional `network` extra.
`PyWhisperCppProvider` is a separate adapter for the independently maintained
`pywhispercpp` binding; its published wheels currently use the CPU. It requires
an explicit worker command, provider environment, model, model ID and language.
Piper also accepts a worker command prefix and a reduced process environment.
PyAV is a separately supplied binding whose wheels include FFmpeg libraries.
No adapter installs these optional packages or chooses their resources.

```python
from miax.neural import NeuralEngine
from miax.neural.speech.operations import SpeechSynthesis, SpeechTranscription
from miax.neural.providers.contracts import ModelConnection
from miax.neural.speech.local.piper import PiperProvider
from miax.neural.speech.local.whisper_cpp import WhisperCppProvider

whisper = WhisperCppProvider(whisper_binary, whisper_weights, model_name="recognizer")
piper = PiperProvider(piper_binary, {"voice": voice_profile})
recognition = ModelConnection("stt", "Local transcription", "whisper", whisper)
speech = ModelConnection("tts", "Local synthesis", "piper", piper)
engine = NeuralEngine({"stt": recognition, "tts": speech})
try:
    transcript = await engine.infer(SpeechTranscription(recognition, "recognizer", prepared_audio)).result()
    clip = await engine.infer(SpeechSynthesis(speech, "voice", transcript.text)).result()
finally:
    await engine.aclose()
    await whisper.close()
    await piper.close()
```

A request returns one complete `Transcript` or `AudioClip`. Streaming speech is
unsupported; observing a request does not make speech incremental. Explicit
cancellation reaches owned subprocess cleanup. To use the adapters without a
Neural Engine, call `transcribe_clip` or `synthesize_clip` directly. See
[Speech and audio](speech-and-audio.md) for capability and ownership details.

## Text streaming

`TextGeneration` uses the provider's capability-aware `generate()` operation.
Ollama streams NDJSON; compatible APIs stream SSE. Missing completion markers
or length stops surface as `ProviderError`s, not successful partial replies.
No automatic retry or non-streaming fallback is performed. Closing a transport
cannot guarantee that a remote provider stopped computing or reversed charges.

## Neural Engine request lifecycle

`miax.neural` submits inference independently of its consumers:

```python
from miax.neural.text.messages import Message
from miax.neural import NeuralEngine, TextGeneration

engine = NeuralEngine()
try:
    request = engine.infer(TextGeneration(
        connection, "selected-model", [Message("user", "Hello")],
    ))
    answer = await request.result()
finally:
    await engine.aclose()
```

`infer(operation)` is synchronous and requires a running asyncio event loop. It
immediately submits exactly one execution and returns its `RequestHandle`.
`InferenceSnapshot.request_id` and `InferenceDelta.request_id` are the
handle's `Identity`. Logs and stored provenance use `str(identity)`. Provider
receipt request IDs remain provider strings; see [Identity](#identity).
Waiting for a result or subscribing never starts or restarts execution. The
operation captures its provider, model and input; text generation copies message
and tool inputs on construction. Catalog selection is explicit preparation, not inferred from
the operation's name.

The generic `InferenceOperation[Output, Delta]` contract has `initial_output()`,
`run()` (an async generator), and `accumulate(output, delta)`. Operations supply
read-only values and must not mutate previously emitted output or deltas.
There are no modality branches in the lifecycle core. `TextGeneration` is the
first operation: its output is a `Message`, its deltas are text or `ToolCall`,
and `stream=False` explicitly selects the provider's complete-response transport
without changing the handle API. Requested unsupported tools fail explicitly;
adapter-level tool support is not proof of model-level support.

For observation, use `contextlib.aclosing`:

```python
from contextlib import aclosing
from miax.neural import InferenceDelta, InferenceSnapshot

async with aclosing(request.events()) as events:
    async for event in events:
        if isinstance(event, InferenceSnapshot):
            show_snapshot(event.output, event.status)
        elif isinstance(event, InferenceDelta):
            show_delta(event.delta)
answer = await request.result()
```

- Every observer starts on its first iteration with the current
  `InferenceSnapshot`, then receives live `InferenceDelta` and state snapshots.
  Registration and snapshot capture are atomic on the owning event loop.
  Revisions increase once per state/output change: no handoff gaps or duplicates.
  A finished request yields just its terminal snapshot. There is no history replay.
- Observers are independent, not competing consumers. Closing or cancelling an
  observer, or cancelling a task awaiting `result()`, does **not** cancel inference.
  `result()` can be awaited repeatedly and raises a safe `ProviderError` on
  failure, or `InferenceCancelled` for a cancelled request.
- Each observer has a bounded queue (64 live events by default, configurable via
  `NeuralEngine(observer_buffer=...)`). Overflow disconnects that observer with
  `ObserverLagged`; it never silently drops events, blocks inference or affects
  other observers. Subscribe again for a fresh snapshot. Accumulated output is
  retained once per handle; this is not an output-size limit.
- `cancel()` requests cooperative cancellation and returns whether this is the
  first accepted request. It is not a completion acknowledgement. Await
  `aclose()` to cancel and wait for upstream cleanup; partial output remains in
  the terminal snapshot. Remote compute termination and refunded charges cannot
  be guaranteed by closing a transport.
- Terminal snapshots retain status, partial/final output, safe error information
  and a `RequestReceipt` with lifecycle timestamps and available inference evidence.
  `receipt.inference` captures the selected connection and requested model plus
  the latest `ProviderReceipt`. Provider-reported model, variant, upstream
  provider, request ID, usage, finish reason and cost remain unknown when the
  protocol does not supply them. Unknown cost is `None`, not zero. Catalog IDs
  describe selection, not proof that a server served those weights.
- The engine retains active requests even with no observers, then releases
  them. Callers retain completed handles only as long as needed. `engine.aclose()`
  permanently rejects new submissions, cancels active work and awaits cleanup.
  `NeuralEngineModule` does this before closing host-owned shared resources.

## Neural capabilities, settings and provider evidence

Discovery requires `discover()` and `capabilities(model)`, independently
of optional operation methods such as `generate`, `embed` and `rerank`.
Providers only implement the operations they support. `TextGeneration` checks
the operation, requested features and settings before generation. Capabilities
report `supported`, `unsupported` or
`unknown`; settings report `configurable`, `fixed`, `unsupported` or `unknown`.
Explicit tools or settings with unknown/unsupported capabilities fail clearly,
without omitting them. The caller decides which tools to offer.

Common text settings use `temperature`, `top_p`, `top_k`,
`max_output_tokens`, `seed`, `stop` (a tuple of strings), `frequency_penalty` and
`presence_penalty`; each adapter reports which it can encode. Invalid values
fail rather than being clipped. Setting support does not imply support for
every value; provider-specific limits may still reject a request.
`AppliedSetting` distinguishes requested, sent and confirmed-applied values.
Sending a parameter is **not** evidence it was honored. Fixed settings matching
the requested value are recorded as fixed and not sent as overrides.
No prices are estimated from token counts.

Provider adapters (all HTTP clients remain caller-owned):

| Adapter | Discovery and capability evidence | Generation and receipts |
| --- | --- | --- |
| `providers.ollama.OllamaProvider` | Installed local models and `/api/show` capabilities/quantization. Cloud aliases are rejected; nothing is pulled. | Complete/NDJSON text and tools; reported token counts. Monetary cost and actual quantization stay unknown unless attested. |
| `providers.openai_compatible.OpenAICompatibleProvider` | Explicitly enabled models from `/models`. Supply per-model `model_capabilities` for endpoint-specific settings/tools; absent information stays unknown. | Complete/SSE text and tools; reported model and usage. Enable `stream_usage=True` only for endpoints supporting that option. An optional `response_observer(headers, status)` sees each chat response's headers, for example rate-limit reports; it cannot change the response. |
| `providers.openrouter.OpenRouterProvider` | Enabled `/models` offerings, supported parameters and upstream identity aliases. A Hugging Face ID can identify a model, not an identical quantization. | Compatible transport plus actual upstream provider, usage and reported cost in `openrouter_credits`. Missing accounting remains unknown, including on free variants. |
| `providers.gemini.GeminiProvider` | Paginated native model discovery and native model metadata, restricted to configured IDs. Tool support is unknown unless supplied in `model_capabilities`; discovery does not claim unsupported per-model facts. | Native `generateContent` / SSE `streamGenerateContent`, system instructions, function calls/results and opaque function-call signatures; model version and token usage including reasoning/cache counts. Cost stays unknown. |

OpenRouter configuration can pin an `upstream_provider`, `quantization`,
`data_collection`, `zero_data_retention` and `max_price`. Requests disable
OpenRouter's automatic provider retry chain (`allow_fallbacks=False`) and require
parameter support (`require_parameters=True`). Leaving its upstream provider
unspecified delegates the initial endpoint choice to OpenRouter, not permission
to change models. Free-tier quotas and data-use terms are service policies, not
hard-coded guarantees or spending enforcement. Hosts explicitly configure
credentials and enabled models; this library never configures a paid service.

## Embeddings and native reranking

`TextEmbedding` (`text.embed`) and `Reranking` (`text.rerank`) use the same
independent request handles, catalog selection, cancellation and evidence
receipts as text generation, without adding modality branches to the engine.
They capture nonempty text inputs and immutable settings at construction.
They do not require a Memory Engine, Tool Engine, research workflow or assistant.

```python
from miax.neural import ModelReference
from miax.neural.vectors.operations import Reranking, TextEmbedding

selected = await engine.resolve(ModelReference(embedding_offering_id),
                                operation="text.embed")
request = engine.infer(TextEmbedding.from_selection(selected, ["first", "second"]))
vectors = await request.result()  # tuple[EmbeddingVector]; index matches input order

ranked = await engine.infer(Reranking(
    ranking_connection, ranking_model, "query", ["first", "second"],
    settings={"top_n": 1},
)).result()  # tuple[RankedDocument]; original document indexes and native scores
```

Embedding coordinates must be finite, nonempty, consistently dimensioned and
returned exactly once per input. The optional positive `dimensions` setting
must match the actual result; it is not silently ignored. Native reranking
returns descending finite relevance scores, unique valid original indexes and
up to the requested positive `top_n` (all documents by default). Scores are
not assumed to be probabilities or comparable across models. No chat-prompt,
cosine-similarity or fabricated-score fallback is used. Malformed/truncated
results fail explicitly, retaining available output and receipts.

- **Ollama:** `/api/embed`, with embedding-only models included in discovery.
  Installed-local checks also apply to embeddings; cloud aliases and missing
  weights fail, never pull. Requests set `truncate=False`.
- **Native Gemini:** `batchEmbedContents` with ordered text parts and optional
  `outputDimensionality`. Capabilities come from the enabled model's advertised
  embedding methods. Unreported model identity/usage/cost remain unknown.
- **Configured compatible endpoints:** float `/embeddings` responses and native
  `/rerank` results using `index`/`relevance_score`, as documented for compatible
  local scoring servers. These are endpoint contracts, not assumed universal
  OpenAI features. Enable `text.embed` or `text.rerank` and the relevant
  `dimensions`/`top_n` settings explicitly in `model_capabilities`; unknown
  capability fails before generation. Non-chat models do not enter chat lists.
- **OpenRouter embeddings:** opt in with `embedding_models=(...)`; discovery
  reads `/embeddings/models` only when enabled. `/embeddings` retains configured
  provider constraints, disabled fallbacks, usage and credit accounting.
  Merely enabling embeddings does not assert native reranking availability.

These are complete/batch provider APIs; per-item handle events do not claim
upstream streaming support. No models, servers, keys or new named hosted
providers are installed/configured. Existing `TextRecovery` and `BudgetedText`
remain text-specific, and no retry, model-choice or spending workflow is
implicitly enabled for these operations. Hosts own provider authorization.

Wire references: [Ollama embed](https://docs.ollama.com/api/embed),
[Gemini embeddings](https://ai.google.dev/api/embeddings),
[OpenRouter embeddings](https://openrouter.ai/docs/api/api-reference/embeddings),
[compatible native reranking](https://docs.vllm.ai/en/latest/serving/online_serving/).

## Local Neural model catalog and exact resolution

`ModelCatalog(path)` uses SQLite at a host-selected path. Its parent directory
must already exist; there is no hidden default data directory. The caller owns
and closes the catalog independently of `NeuralEngine.aclose()`. It stores
families, models, variants and connection-specific offerings, capabilities,
availability observations, aliases and caller-supplied offering properties.
It stores neither credentials nor conversations. The catalog generates its own
row ids in the same SQLite transaction as the row, so a row and its id are
never saved separately. It does not use an `IdentityRegistry`. Caller-supplied
ids stay host keys. The `identity` column remains weight evidence, not a
registry identity.

```python
from miax.neural import ModelCatalog, ModelReference, NeuralEngine, TextGeneration

with ModelCatalog(data_directory / "models.sqlite") as catalog:
    engine = NeuralEngine(connections, catalog=catalog)
    try:
        discoveries = await engine.discover()  # metadata only; inspect each .error
        # Choose an ID from catalog.entries()/offerings(), not a provider name.
        selected = await engine.resolve(
            ModelReference(selected_variant_id, providers=("local", "approved-api")),
            features=("streaming",),
        )
        request = engine.infer(TextGeneration.from_selection(selected, messages))
        answer = await request.result()
        evidence = request.snapshot.receipt.inference
    finally:
        await engine.aclose()
```

IDs are generated locally and persist across refreshes and reopenings. `put()`,
`put_offering()`, `set_alias()`, `aliases()`, `rekey()` and `rekey_offering()`
let an external synchronizer explicitly manage identities and links. Namespace
provider aliases by connection. Synchronization and its conflict policy remain
outside the engine. A successful discovery atomically refreshes one connection;
missing offerings become unavailable rather than being deleted. A failed
discovery reports an error without replacing the prior snapshot with an empty
catalog. Availability is an observation, not a continuous health guarantee.
When reported identity/quantization changes beneath an alias, refresh retires
the old offering rather than silently retargeting its ID.

Matching is conservative and rule-based: explicit canonical model identity can
join models, but similar display names, architecture families and quantization
labels never establish exact variant equality. Unknown variants stay separate.
External, evidence-backed identity correction uses the same catalog mutation
API. Inference-assisted proposals add an explicit review step; research and
automatic model-selection policy remain separate.

### Inference-assisted model matching

`miax.neural.knowledge.ModelKnowledge` is a separate, optional SQLite store for
dated `ModelEvidence` (model ID, task area, source, normalized value and
uncertainty). `record()` appends evidence; `evidence()` retains attribution and
conflicting observations. `estimate()` uses a caller-supplied time, half-life
and optional per-source weights, excludes future observations, and returns
`None` if no observation has usable weight. Its uncertainty reflects age and
disagreement; it is a heuristic, not a calibrated probability. The host owns
identity mapping, evidence collection, privacy and selection policy. The host can
also record an outcome ID and attach one explicit boolean rating with an optional
note; the rating and corresponding `user-feedback` evidence are written
atomically. Notes are private data: the host protects the database file.
`record_outcome_evidence` attaches another attributed observation to a known
outcome without changing its explicit feedback; the host defines its meaning and
weight.

`miax.neural.selection.ModelSelector` is a separate, opt-in selection mechanism.
The host supplies candidates with explicitly known cost class, capabilities,
availability, data-policy permission, quota and optional quality and reliability
`ModelEstimate`s. Reliability is a bounded, secondary adjustment to quality,
not evidence that an answer is correct; an optional `speed` estimate (1 fast,
0 slow) is a smaller one.
Unknown cost requires explicit paid approval, as does a paid offering. Exact
choices still pass eligibility checks and produce no alternative model. Known
exhausted or reserved quota, unconfirmed features, forbidden data policies and
missing required strength are ineligible. Evidence-backed candidates rank by
estimate minus uncertainty; a sticky eligible choice takes precedence. Without
evidence, a host-supplied `prior` (0 to 1, from quick facts such as context
size or tool support) ranks candidates; without one, a supplied free router is
preferred. Either result is provisional.
The result includes eligible alternatives but never runs or retries inference.
The host must source current facts, scope approval and enforce spending at
submission time; selection is not a billing guarantee.

`miax.neural.quota.QuotaTracker` keeps each connection's remaining request
allowance from provider reports: `report(connection, remaining, reset_in=)`,
`observe_headers(connection, headers)` for `x-ratelimit-remaining-requests`
(and its `-day`/`-minute` forms with their reset headers), `used(connection)`
for each request made since the report, and `limited(connection,
retry_after=)` for a refusal, which cools the connection down and treats a
known allowance as exhausted. A connection without a report has unknown
quota, never an assumed one. Pass `remaining()` to a `Candidate` and a role's
reserve as `ModelRequirement.quota_reserve`.

`ModelMatcher` compares two explicit catalog model IDs using a caller-selected
inference connection/model and caller-supplied, dated source excerpts:

```python
from miax.neural.catalog.matching import ModelMatcher
from miax.neural.catalog.match_records import MatchEvidence

proposal = await ModelMatcher(engine, research_connection, research_model).propose(
    catalog, source_model_id, target_model_id,
    evidence=(MatchEvidence(source_url, supporting_excerpt, observed_at),),
)
# A caller (which may itself be automated) reviews the evidence and uncertainty.
catalog.review_match(proposal.id, "accept")  # only an evidence-backed "same" claim
canonical = catalog.canonical_model(source_model_id)
catalog.review_match(proposal.id, "revoke")  # undo only this approved relationship
```

Proposal generation never changes identity. Judgments are `same`, `different`
or `uncertain`; positive/negative claims need citations to supplied sources.
Sources remain evidence supplied by the caller, not independently verified
facts merely because inference cited them. The matcher does not browse, install
models, select a research model, retry, or trigger inference during discovery.
The host owns source acquisition/freshness and any cost authorization.

The catalog persists snapshots, dated evidence, reasons, inference provenance
and review state. `matches()` / `get_match()` expose them. Callers can also use
`match_context()` and `propose_match(context, assessment)` with another research
component. Metadata changes during inference or before acceptance produce
`match_stale`, not a silently applied outdated judgment. Uncertain/different
claims cannot be accepted as identity links; proposals can be rejected.

Acceptance adds a reversible model-only link to the target canonical model.
Existing model, variant, offering and alias IDs are preserved, including across
explicit rekeys. Neither variant equality nor original-variant certainty is
inferred: multiple known originals in a linked group remain ambiguous, and
exact variant/offering references never gain another variant's offerings.
Revocation removes that relationship without deleting records or undoing
independently approved links. A pending proposal whose IDs are rekeyed requires
a fresh assessment; historical snapshots retain the original evidence.

Opening a version-1 catalog upgrades it in place to schema 2, preserving its
entries, offerings and aliases. Older framework versions reject schema 2;
retain a backup before a manual downgrade.

### Exact resolution

`ModelReference.id` selects an exact offering, variant or model. A model selects
its uniquely identified original variant; an unknown/ambiguous original or an
unavailable original fails, without substituting a quantized variant. Select a
variant ID explicitly when that is what is wanted.

There is **no strict/non-strict mode**:

- `providers=("a",)` means connection a or failure.
- `providers=("a", "b")` permits selection-time fallback to b, preserving the
  exact model and variant, operation, settings and every explicit requirement.
- Omitting providers leaves the provider unspecified among configured eligible
  offerings; it does not leave the model or variant unspecified.
- `requirements={"local": True}` matches host-declared offering properties.
  Unknown properties cannot satisfy requirements. The host must supply evidence
  for properties such as privacy/locality; discovery does not invent them.

Resolution performs metadata-only availability/capability preflight. A finite,
ordered candidate search may reject an unavailable or incompatible offering;
authentication, rate-limit and malformed-response errors are surfaced rather
than hidden behind another connection. `ResolutionError` exposes the reference,
per-offering rejections, failed criteria and safe reasons. A successful selection
retains rejection notes in its inference receipt. After submission, provider
failure returns partial output, available evidence and the error: it never
retries, switches providers, changes models, truncates context, or drops settings.
Closing an HTTP transport cannot guarantee stopping remote computation or
reversing charges. Model selection policy, budgets, research and cross-device
catalog synchronization remain external/follow-up work. An optional caller-owned
recovery mechanism is separate from the single-execution engine API.

## Explicit text recovery

`miax.neural.recovery.TextRecovery` is an opt-in orchestrator, not a change to
`NeuralEngine.infer()` or any provider adapter. Supply an explicit attempt limit
and an explicit ordered list of permitted connections:

```python
from contextlib import aclosing
from miax.neural.recovery import RecoveryCompleted, RecoveryStarted, TextRecovery

reference = ModelReference(exact_variant_id, providers=("primary", "approved-alternative"))
async with aclosing(TextRecovery(max_attempts=2).run(engine, reference, messages)) as events:
    async for event in events:
        if isinstance(event, RecoveryStarted):
            # Observe this independent request's snapshots/deltas normally.
            async with aclosing(event.request.events()) as output_events:
                async for update in output_events:
                    show(update)
        elif isinstance(event, RecoveryCompleted):
            answer, attempts = event.output, event.attempts
```

Consuming this workflow drives recovery; it is not an independent observation
subscription. Each `RecoveryStarted` exposes a normal immediately submitted
request handle. Closing the workflow cancels its current request and prevents
later attempts. Cancelling an attempt also terminates recovery; merely detaching
an observer from that attempt retains the request handle's normal semantics.

Only `provider_unavailable`, `provider_timeout` and `provider_busy` failures
before **any** text (including whitespace) or tool-call output can advance to
another permitted connection. A connection never starts a second generation
attempt (metadata preflight may check availability again). The first
resolved model and variant anchor every subsequent attempt; messages, tool
declarations, settings and explicit requirements stay fixed. Exact offering
references never switch offerings. Changed catalog identity, authentication,
rate limits, malformed responses, cancellation and all partial-output failures
are terminal. Recovery never changes models/quantization or splices output.

`RecoveryFinished` and `RecoveryCompleted` retain each attempt's request ID,
original reference, status, output, error and full lifecycle/provider receipt.
`RecoveryError.attempts` retains completed attempts on failure; `.cause` retains
the terminal provider/resolution error, including structured selection details.
An initial preflight failure still raises its normal selection error without
claiming a generation attempt occurred.

By itself this mechanism does not execute tools, research alternatives, infer
that an offering is free, enforce budgets/quotas or obtain spending approval.
Its optional `authorize(operation)` callback returns an `AuthorizedTextAttempt`:
an inference operation that exposes the captured text operation through
`.operation` and runs it unchanged. Recovery rejects a different operation
before submission. `BudgetedText` is one implementation; callers can supply
other guards without a spending ledger. The caller must
authorize the permitted connections and repeated attempts, which can incur
charges even when earlier attempts returned no output. Unknown accounting stays
unknown in every attempt's receipt. Hosts opt in explicitly.

## Scoped spending authorization

`miax.neural.budget.spending.SpendingLedger` provides opt-in policy mechanisms in a separate,
explicit SQLite file in a host-owned private directory. It does not collect
user approval or choose models. The host calls `approve(scope_id, offering_id,
amount=..., currency=..., expires_at=...)` only after approval for that exact
model/connection offering within a bounded task/session. Reapproving a cap never
resets existing charges or reservations; revocation blocks new paid reservations
without pretending outstanding remote work was refunded. Each quote generates
its own id, and the ledger stores it with the reservation in its own SQLite
transaction. The ledger does not use an `IdentityRegistry`.

```python
from miax.neural.budget.spending import BudgetedText, SpendingLedger, SpendingQuote

with SpendingLedger(data_directory / "spending.sqlite") as ledger:
    # The application has collected this scoped approval.
    ledger.approve(scope_id, selected.offering.id, amount=approved_amount,
                   currency=approved_currency, expires_at=approval_expires_at)
    operation = TextGeneration.from_selection(selected, messages, settings=settings)
    quote = SpendingQuote(operation, verified_upper_bound, price_source, price_basis,
                          observed_at, quote_expires_at)
    decision = ledger.evaluate(scope_id, quote)  # preview, not a reservation
    request = engine.infer(BudgetedText(ledger, scope_id, quote))
    try:
        answer = await request.result()
    finally:
        await request.aclose()  # close all active requests before closing ledger
    accounting = ledger.get(quote.id)
```

`verified_upper_bound` is a `Cost` covering **all** potential charges for the
captured operation, including its input, output limits and requested features.
The host supplies sourced, dated, expiring pricing evidence and its basis; this
library does not invent token prices or derive a bound from incomplete facts.
If a credible bound or currency/unit is unknown, `evaluate` explains the denial
and guarded inference fails before contacting the provider. A verified zero
upper bound requires no paid grant. A model name such as `:free` is not evidence
of zero price. Hosts can evaluate dynamically discovered offerings; no ordered
model ranking/list or different-model fallback is built into this mechanism.

Reservations and quota debits commit together under a SQLite write lock, so
concurrent requests/processes sharing this file cannot reserve beyond the
approved cap. Monetary comparisons are exact, without binary floats or Decimal
context rounding. Each quote authorizes at most one attempt. `BudgetedText`
preserves normal independent request handles, output, cancellation and receipts.
Use recovery's `authorize` callback to quote/guard each retry separately; a
denied paid target cannot reach generation.

Known same-unit actual cost replaces the held upper bound. Unknown accounting,
including on failure/cancellation, remains unknown and keeps the reservation
until `settle()` receives known accounting; it is never treated as zero/refund.
`reservations(scope_id)` and `get()` expose obligations after reopening.
Actual cost above the quote or a currency discrepancy is recorded, makes the
request fail explicitly and blocks further scoped attempts. `review_overrun()`
acknowledges a known same-unit discrepancy without refunding charges or enlarging
approval. Unknown currency conversion is never guessed. Remote providers may
violate a quote: this is an admission/accounting mechanism, not a guarantee of
an external bill or a way to undo already incurred charges.

For known request-count quotas, `set_quota()` requires a sourced current
remaining allowance and expiry. Quotes declare applicable `quota_ids`, which
may be shared across offerings/connections. Missing/expired/exhausted declared
quotas deny submission. Active-window refreshes can tighten but never refund
locally admitted requests; a new window needs a new observation. No provider
limits are hard-coded, no token quota is inferred from request counts, and
undeclared limits or activity outside this ledger cannot be enforced. Hosts
own accurate quota metadata and source refresh.

Calling `infer(TextGeneration(...))` directly does not activate this policy.
The host must use the guard for workflows governed by its grants; engine,
provider and host defaults are unchanged. Model research,
shortlisting and the choice of which permitted model best fits a task remain
separate work.

## Task Engine

`miax.tasks.TaskEngine` tracks and controls all current work: replies,
delegated agents, background jobs and scheduled work. It knows nothing about
what the work is.

```python
from miax.tasks import TaskEngine

tasks = TaskEngine(events=event_engine)       # lifecycle notices, optional

async def reply(control):
    control.report('delta', text='Hel')       # in-process listeners only
    extra = control.pending()                 # messages sent while busy
    if not await control.pause('max_steps', {'steps': 24}):
        return None
    return 'Hello.'

info = tasks.start('reply', 'Reply in chat 1', reply, lane='chat:1', owner='roscoe')
result = await tasks.wait(info.id)
```

`start(kind, title, work, parent_id=, lane=, owner=, metadata=, id=,
inherit_trace=True)` queues the work and returns its `TaskInfo` at once. Work
is an async function taking a `TaskControl`. Tasks in the same `lane` run one
at a time in order; different lanes run concurrently. `wait(id)` returns the
result or raises `TaskError` (`stopped` or `failed`); the failure's own code is
kept as `info.error`.

`TaskControl` gives the work `receive()` and `pending()` for messages sent with
`send(id, message)`, `report(kind, **data)` for progress, `update(**metadata)`,
and `pause(reason, details)`, which waits for `resume(id, proceed)`; stopping a
paused task answers false. `stop(id, subtree=True, reason=)` stops a task and
its children; a queued task keeps its place in its lane until the work before
it ends. `info`, `tasks(include_finished=, kind=, owner=, parent_id=, lane=)`
and `tree()` list work. Finished tasks are kept up to `history` (200).

`schedule(kind, title, build, delay=, every=, lane=, owner=)` starts
`build()` after a delay and, with `every`, repeatedly;
`cancel_schedule(id)` and `schedules(owner=)` manage them.

`subscribe(listener)` receives every `TaskEvent` in-process, including
reports, which may carry content. With an Event Engine, lifecycle notices
(`queued`, `started`, `paused`, `resumed`, `finished`) are published as
`miax.tasks.task/1` with ids, kinds, status and owner, never titles or
content. Each run is a `task.run` step with its `task_id`; with
`inherit_trace=False` it starts a trace linked to the caller's.
`TaskEngineModule` provides `miax.tasks/1` (`TASK_ENGINE`) and uses the Event
Engine when present.

## Agents

`miax.agents` is for delegated workers: other agent products driven through
their command lines, and internal helpers. Each instruction runs as an `agent`
task, so delegations are listed, paused and stopped like any other work.

```python
from miax.agents import Agents, Helper, claude_code, codex, copilot_cli

agents = Agents(task_engine, [claude_code(allow_cwd=True), codex(allow_cwd=True), copilot_cli(allow_cwd=True)])
agents.subscribe(lambda delegation: print(delegation.id, delegation.status, delegation.result))
record = agents.delegate('codex', 'Fix the failing test.', cwd='/path/to/repo',
                         parent_task='reply-1', conversation='chat:1')
agents.send(record.id, 'Also update the changelog.')
```

An `Agent` has `id`, `name`, `description`, `available()` and
`run(instruction, session=, cwd=, model=)` (and `needs=` when it sets
`supports_model_requirements`), which yields `AgentOutput` (`session`,
`text`, `tool`, `result`, `error`). `available()` lists the agents usable on
this device; `delegate` refuses others (`unavailable`). A delegation started
from a running task becomes its child, so stopping that task stops it.
`send` steers a running delegation (handled after its current instruction) or
continues a finished one's session in a new run. `stop`, `delegation`,
`delegations(conversation=, running=)` and `transcript(id, last=)` inspect
and control them. Listeners hear when each run finishes, with its `result` or
`error`, so the result can be reported where it was asked for.

`CommandAgent` runs a JSON-lines command and parses its output; presets cover
Claude Code (`claude -p --output-format stream-json`), Codex (`codex exec
--json`), GitHub Copilot CLI (`copilot -p --output-format json`, with
`--allow-all-tools` because a prompt-mode run cannot ask) and the legacy
OpenHands CLI (`openhands --headless --json`, which auto-approves actions). A
working directory is used only when the adapter sets `allow_cwd`.
Claude Code, Codex and Copilot CLI accept an explicit model via `delegate(...,
model=...)`. Unsupported agents reject it; it is never silently ignored. The
model remains attached to continuation runs. `Agents(..., requires_approval=)`
or `AgentsModule(..., requires_approval=)` can supply a host policy receiving
the agent and model. When true, each run pauses as `agent_spending_approval`
before the agent starts. The host must authenticate and bind its decision to
that exact task and choice before calling `TaskEngine.resume`; the framework
does not determine external billing or authenticate the decision. Each
individual instruction, including queued follow-ups, has a fresh `approval_id`
in task metadata, so a host can reject stale or replayed decisions.

`Helper(id, name, description, instructions, tools=, model=, offer=, resolve_model=, resolve_needs=)`
is an internal agent: it runs the tool loop with its own instructions and keeps a
short private transcript per session. By default it is not offered the agents
tools. An optional host-provided `resolve_model(name)` returns a model for an
explicit delegation choice; without it, explicit choices are rejected. An
optional `resolve_needs(ModelNeeds)` chooses a model for a delegation that
names what it needs (`task_area`, `minimum_strength` from 0 to 1) instead of a
model; `delegate(..., needs=)` and the `delegate` tool's `task_area` and
`minimum_strength` fields reach it, and agents without it reject needs
(`model_unsupported`). A delegation takes an exact model or needs, not both.
Either resolver may be async. The host resolvers and approval policy must
enforce availability and spending rules.

`agent_tools(agents)` provides `list_agents`, `delegate`, `list_delegations`,
`read_delegation`, `message_delegation` and `stop_delegation`, with guidance.
`delegate` takes the parent task and conversation from the caller's
`ToolInvocationContext`. `AgentsModule(agents)` provides `miax.agents/1`
(`AGENTS`) and the tools; it requires the Task Engine, and `agents` may be a
function of the module context, called at each start.
