# Python API reference

Implemented Python contracts, examples and resource-lifetime rules. See the
[root README](../README.md) for setup and the
[framework architecture](framework-architecture.md) for ownership and design.

## Identity registry

`miax.identity.IdentityRegistry` mints opaque `Identity` values for component
instances such as module authorities, inference requests, event
subscriptions, tools, and calls. Callers compare,
hash, and store `str(identity)`. They do not choose the identifier. The text
is a UUID and is the only form that crosses a storage or log boundary.

`IdentityRegistry()` keeps issuance in memory. `IdentityRegistry(path)` saves
the root, types, issuances, and relations in SQLite and reopens that same root.
An authority may register types and issue identities. A subject identity cannot.
Type IDs use the same `name/N` grammar as contracts. Registration records the
registrar, whether instances may issue further identities, and whether those
instances must be saved. A durable type cannot be issued on a memory-only
registry.

Registering the same type ID with the same definition succeeds again. A
different definition raises `IdentityError` (`conflict`). `resolve` returns
the issuance for both active and retired identities. `issued_by` lists the
identities an authority issued. `relate(source, name, target)` records a link
and does not change who issued either identity. Operations that need a live
identity use different errors for `unknown_identity` and `retired`. Retire is
allowed only for the issuer, and retiring an authority retires the identities
it issued. Each identity has one issuer, that issuer must be active, and a
cycle in the issuer chain is rejected.

Core owns an identity registry the same way it owns the contract registry.
It constructs a `ModuleManager` with both and keeps that manager as
`core.modules`. The host adds, looks up, starts, and stops modules on the
manager. Core does not forward those calls. The manager holds the module
entries and the composition state (`stopped`, `starting`, `ready`,
`stopping`). It is not a module and does not replace either registry.
`core.modules.module('miax.neural')` stays a string lookup. On `add`, the
manager mints a `miax.core.module/1` authority when the module has none. A
supplied identity must already be an active authority of that type in Core's
registry. On stop, the manager releases that module's contract registrations
and subscriptions.

`NeuralEngineModule.start` binds the engine to that registry and to the
module authority. `infer` then mints `miax.neural.request/1` (`REQUEST_TYPE`;
instances cannot issue and are not durable) and retires it when the request
reaches a terminal state. `InferenceSnapshot.request_id` and
`InferenceDelta.request_id` are that `Identity`. Upstream provider request IDs
stay provider strings. An engine used without Core keeps a private registry
until it is started as a module; start replaces that registry when no request
is still active. `EventEngineModule.start` binds that same registry when no
event subscription is still open. Subscription issuance is described under
Event Engine.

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

An event type uses the `name/N` grammar. An active authority registers it on
the engine. The definition is the type id and that registrar. Registering the
same definition again succeeds. A different registrar raises `EventError`
(`conflict`). Delivery matches the type exactly. There is no type hierarchy
and no prefix filter.

An `Event` carries its type, schema version `1`, a JSON-compatible payload,
and an origin `Identity`. The payload is copied for each subscription and
cannot hold live objects. Tuples, non-string keys, non-finite numbers, and
identities are refused. The origin must already exist and be active. It does
not have to be an authority. The engine does not mint a publisher identity.

`subscribe(type_id, subscriber=...)` mints `miax.event.subscription/1`
(`SUBSCRIPTION_TYPE`) with that subscriber as issuer. Instances cannot issue
identities and are not durable. The subscriber must already be an active
authority. `cancel` retires only that subscription. Events already accepted
remain available to `pull`. Retiring the subscriber cascades through the
identity registry, so every subscription it issued is retired and later
publishes are not delivered there.

Each subscription has its own bounded queue, 64 events by default
(`queue_size`). `publish` returns when every matching active subscription has
accepted the event. A full queue is cleared, one lag marker is left, and that
subscription is retired. Other subscribers still receive the event, and the
publisher is not failed. The owner subscribes again to continue. `pull`
returns the next event, or `None` when the queue is empty, including after the
subscription has been retired. The lag marker raises `EventError` (`lagged`).
`receive` waits for the next event on a running loop. It raises `lagged` for
that marker, `retired` when the subscription is retired and the queue is
empty, and `closed` when the engine is closed and the queue is empty.

`close` stops new registration, subscription, and publication, and retires
subscriptions that are still open. Stopping `EventEngineModule` closes the
engine.

`EventError` codes are `invalid_type`, `unknown_type`, `conflict`,
`invalid_event`, `not_an_authority`, `unknown_identity`, `retired`, `lagged`,
and `closed`.

An engine constructed with an identity registry keeps that registry.
`EventEngine()` keeps a private one. `bind(identities)` switches to another
registry only when no subscription is still open. If
`miax.event.subscription/1` is already registered with `can_issue` false and
`durable` false, the first registrar remains, even when that registrar is a
different identity. A registration that can issue identities or is durable is
refused.

Neural observation stays on the request handle. This engine does not carry
inference events. It has no daemon, callback, acknowledgement, retry, replay,
or cross-process transport.

```python
from miax.core import Core
from miax.event import Event, EventEngine
from miax.event.module import EventEngineModule

engine = EventEngine()
core = Core()
core.modules.add(EventEngineModule(engine))
await core.modules.start()
authority = core.modules.module('miax.event').identity
engine.register_type('sensor.reading/1', authority=authority)
subscription = engine.subscribe('sensor.reading/1', subscriber=authority)
engine.publish(Event('sensor.reading/1', {'value': 1}, authority))
reading = subscription.pull()
```

## Tool Engine

The framework does not provide a conversation runner, agent loop, or chat server.
A host provides the message history and tool definitions to `TextGeneration`
and gets text and structured tool calls back. `Message`, `ToolSpec`, and
`ToolCall` live in `miax.neural.text.messages`. The Neural Engine does not
invoke tools. The Tool Engine does not submit inference.

`ToolEngine.specs()` reads the tools already registered with the engine. It
does not ask providers again. A host selects from those records and can send
`RegisteredTool.spec()` to a model as a `ToolSpec`. If the host approves a
model's request, it calls `await engine.invoke(call.name, call.arguments)`.
The model call id and provider metadata stay on the inference side. The host
decides whether to feed the result back to the model.

`ToolEngineModule` provides `miax.tools/1` (`TOOL_ENGINE`) and subscribes to
`miax.tools.provider/1` (`TOOL_PROVIDER`). On start it binds Core's identity
registry when no tool or call from the engine's current registry is still
active. `ToolEngine()` keeps a private registry until then. `ToolProviderModule`
sets the provider's `authority` to the module authority before providing it.
The engine then issues each accepted tool as `miax.tools.tool/1` (`TOOL_TYPE`)
from that authority. A tool name is the invocation key: 1-64 characters of
letters, digits, `_`, and `-`. A tool identity is minted separately.

The stored definition holds the description, input schema, optional output
schema, and hints. Hints are `read_only`, `destructive`, `idempotent`, and
`open_world`. They are data. The engine does not treat them as permission.
`miax.tools.system.system_tools()` offers `get_current_time`, marked read-only.
`NativeTools` hosts in-process functions, synchronous or asynchronous.

The same provider may register the same name and definition again, and that
identity stays. A changed definition retires the old identity and issues a new
one. `refresh` re-reads one provider: new names are issued and removed names
are retired. Two providers using one name is a conflict. The second tool is
refused, the first stays, and `add_provider` or `refresh` returns that
`ToolRefusal`. Later `engine.refusals` still lists it. Removing the first
provider does not adopt the second tool until that provider is refreshed.

A definition is refused when a schema uses `$ref`, `anyOf`, `oneOf`, `allOf`,
or `not`. Accepted schemas are object schemas whose properties use `string`,
`number`, `integer`, `boolean`, `array`, and `object`, plus `required`,
`enum`, and boolean `additionalProperties`. `ToolRefusal.code` is
`invalid_name`, `invalid_schema`, or `conflict`.

`invoke` checks the arguments before the function runs. A missing required
field, a wrong type, or an unexpected field when `additionalProperties` is
false becomes `invalid_arguments` and does not call the function or the gate.
The host may set `engine.gate` to a function of `(tool, arguments, call)`.
Return `True` to run the tool. Any other result is `denied` and does not call
the function. With no gate, calling `invoke` is the host's decision. The
engine does not open a dialog.

Every attempt on a known tool mints `miax.tools.call/1` (`CALL_TYPE`), issued
by the same provider authority, and links it to the tool with `invokes`. The
`ToolResult` carries that identity. The identity is retired when the attempt
finishes, including denial, invalid arguments, timeout, and a tool exception.
An unknown tool returns `unknown_tool` and does not mint an identity. Timeout
defaults to 30 seconds (`timeout`) and result text to 16,000 characters
(`max_result`).

`ToolResult.code` is `ok`, `unknown_tool`, `invalid_arguments`, `denied`,
`timed_out`, or `failed`. `is_error` is false only for `ok`. Ordinary failures
stay results and are not raised. `ToolResult(message, True)` remains a failure
when the caller does not choose a code.

`miax.tools.tool/1` and `miax.tools.call/1` cannot issue identities and are
not durable. If either type is already registered with those flags, the first
registrar remains, even when that registrar is a different identity. A
registration that can issue identities or is durable is refused. When the type
is missing, the engine registers it with the registry root. Provider
authorities issue the tool and call instances.

No MCP client is included. A later adapter implements the provider protocol:
list tools, invoke one by name, and map content plus an error flag onto
`ToolResult`. Remote annotations stay untrusted data. The tool engine does not
publish events. A host that wants a call event can publish it from the result.

```python
from miax.core import Core
from miax.tools import (
    NativeTools, ToolDefinition, ToolEngine, ToolEngineModule, ToolHints, ToolProviderModule,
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
core.modules.add(ToolProviderModule(tools))
core.modules.add(ToolEngineModule(engine))
await core.modules.start()
offered = engine.specs()[0].spec()
result = await engine.invoke("echo", {"text": "hi"})
```

`ToolError` codes for refused engine operations include `conflict`,
`not_an_authority`, `unknown_provider`, and `failed`. Identity failures keep
their registry codes. A refused definition is a `ToolRefusal`, not a raised
`ToolError`.

## Speech and audio

`miax.audio` provides `AudioClip`, `PreparedAudio` and `FFmpegAudioProcessor`.
Audio preparation is separate from transcription, synthesis, capture and playback.
Piper and whisper.cpp implement the Neural speech provider contracts directly.
Pass configured executable and model paths; discovery neither starts a worker
nor installs a model. Whisper uses the optional `network` extra.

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
`Identity` minted for that submission and retired at a terminal state. Logs
and stored provenance use `str(identity)`. Provider receipt request IDs remain
provider strings; see [Identity registry](#identity-registry).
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
| `providers.openai_compatible.OpenAICompatibleProvider` | Explicitly enabled models from `/models`. Supply per-model `model_capabilities` for endpoint-specific settings/tools; absent information stays unknown. | Complete/SSE text and tools; reported model and usage. Enable `stream_usage=True` only for endpoints supporting that option. |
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
It stores neither credentials nor conversations. Pass a saved
`IdentityRegistry` to mint generated discovery and match row ids as
`miax.neural.catalog/1`. Caller-supplied ids stay host keys. The `identity`
column remains weight evidence, not a registry identity.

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
without pretending outstanding remote work was refunded. Pass the same saved
`IdentityRegistry` to require each quote id to be an active `miax.neural.grant/1`
identity. The reservation stores `str(identity)`.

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
provider, assistant and Roscoe defaults are unchanged. Model research,
shortlisting and the choice of which permitted model best fits a task remain
separate work.
