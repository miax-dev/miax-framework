# MIAX framework

Reusable modular Python components for building assistants: Core, inference,
tools, stateful assistant interactions and optional hosting/operations adapters.
Roscoe consumes this repository; no assistant identity or web UI
belongs here.

See [the framework architecture](docs/framework-architecture.md) for the layered
model and where reusable parts belong.

## Modules

- `miax.core`: module lifecycle, dependency ordering and contract registration.
- `miax.neural`: caller-owned inference requests, selection and provider contracts.
- `miax.conversation`: stateless text replies through a supplied Neural Engine.
- `miax.assistant`: optional stateful interactions, context and recording through
  a supplied Neural Engine and state store.
- `miax.providers.ollama`: `OllamaProvider`, using a caller-owned `httpx.AsyncClient`.
  Discovers installed models with names/disk sizes, rejects remote-backed entries,
  and validates each selected model before requesting a complete or streamed response.
- `miax.providers.openai_compatible`: enabled-model discovery and complete/streamed text chat
  through a caller-configured OpenAI-compatible HTTP endpoint. Keys are scoped
  to that adapter's requests and excluded from its representation. Safe errors
  distinguish authentication, usage limits, and unavailable providers/models.
- `miax.http_api`: optional FastAPI chat/models/health endpoints, validation, and error
  mapping. The host supplies the engine, reply handler, identity and resource
  lifespan. Install the `http` extra to use it.

The base Python package has no third-party dependencies. Install the `network`
extra for HTTP provider adapters or the Whisper worker client; in-process Core
and inference do not require HTTPX. These extras select dependencies, not runtime
composition.

These are Python modules in one repository. No plugin registry, nested
submodules, separate conversation repository, or workflow engine is introduced.

The optional Rust supervisor includes a language-neutral control protocol under
`supervisor/protocol` and a Unix-domain-socket server under `supervisor/server`.
The protocol defines version negotiation, lifecycle requests, operation
tracking, and progress messages independently of Roscoe's product configuration.
The server validates peer credentials through an application-supplied policy,
applies configured socket permissions, and provides idempotent operation
request IDs. The `miax-supervisor` binary under `supervisor/supervisor` runs an
application-configured runtime with readiness checks, graceful stop, crash
recovery, rotating logs and incident bundles; see
[the supervisor service](docs/supervisor.md).
The same service assembly is available as `miax_supervisor::service::run`;
hosts can implement `service::Supervisor` and call `service::run_with` to
specialize runtime creation or control composition without copying service
lifecycle. The default methods provide the standard behavior.
`supervisor/packages` provides signed package catalogs, verified
HTTPS downloads, staged installation with atomic activation, rollback and crash
recovery, an installed-package inventory, and dependency/update planning; its
`miax-catalog` tool creates signing keys and signs or verifies catalogs (see
[the package catalog](docs/package-catalog.md)). `miax-launcher` under
`supervisor/launcher` starts the supervisor and switches to a newly installed
supervisor version with a health check and automatic rollback. Run the focused tests with
`cargo test --manifest-path supervisor/Cargo.toml`.

## Conversation and HTTP contract

For stateless text, construct `ConversationRunner(neural, instructions)` with
a caller-owned `NeuralEngine(connections)`, where each
`ModelConnection(id, name, kind, provider)` has stable application-owned identity. A provider
implements discovery and its supported inference operations. Every
`assistant.reply(history, connection_id=..., model=...)` supplies its selection explicitly; no
process-wide mutable model setting, router, or automatic fallback is introduced.

- `GET /health`: application identity, not model readiness.
- `GET /models`: `{connections: [...], models: [...]}`. Connection summaries
  include ready/empty/error status and safe errors. Models include `name`,
  nullable `size_bytes`, `connection_id`, `connection_name`, and provider kind.
  Discovery runs concurrently and isolates connection failures.
- `POST /chat`: `{ "connection_id": "local", "model": "installed-name", "messages": [...] }`;
  response contains the assistant message and the connection/model selection.

The same model name can exist on several connections; it is never a global key.
The application may call `neural.replace(connections)` after saving settings. Each
reply captures its provider before awaiting generation, so an in-flight turn
keeps its original target. Removed connections fail without fallback. Configuration
storage, credential entry, and enabled-model decisions belong to the host.

For stateful interactions, construct
`AssistantRuntime(identity, neural, store, instructions=...)` instead.
Neither interface creates another engine. The caller closes active interactions
and calls `neural.aclose()` before closing shared provider resources.
`create_chat_app(neural, assistant_name=..., reply_handler=...)` requires explicit
reply behavior; it never chooses between stateless and stateful execution.

The Ollama adapter checks `/api/tags` before each generation and inspects the
selected `/api/show` metadata to reject cloud aliases. It never pulls a missing
model. Catalog and inspection calls time out after 3 seconds; generation after
120 seconds. Missing, stale, cloud, or non-generation models fail clearly rather
than changing the model. Browser preferences and UI belong to the consumer.

The compatible API adapter expects `GET /models` with `data[].id` and
`POST /chat/completions` with `choices[0].message.content`. It exposes only
caller-enabled IDs present in the catalog; catalog capabilities are not guessed.
The caller supplies an API base URL and optional key plus a shared HTTP client.
Catalog requests time out after 5 seconds; generation after 120 seconds. It does
not perform automatic retries or paid fallback. Native Gemini and OpenRouter
have separate adapters described below.

## Speech transcription

`miax.audio` supplies `AudioClip`, `PreparedAudio`, and `FFmpegAudioProcessor` for
bounded decoding, PCM conversion and optional light denoising independent of a
browser. `miax.speech.transcription` supplies `Transcriber` and `Transcript`;
`miax.speech.whisper_cpp.WhisperCppTranscriber` uses an application-configured
whisper.cpp executable and model, kept warm over a loopback worker with a private request namespace.
The host owns setup/resource locations and calls `close()` on shutdown. Cancelling
transcription terminates the owned worker; later requests explicitly restart it.
No downloads or assistant interactions occur here. Read the
[approved speech architecture](docs/speech-and-audio.md) before extending it.
`miax.speech.synthesis` defines `Synthesizer` and `VoiceProfile` (model,
speaker and supported timing settings). `miax.speech.piper.PiperSynthesizer`
uses a host-installed Piper Python environment (`-m piper`) or, with
`module=False`, a standalone Piper executable to produce bounded mono PCM16 WAV
`AudioClip`s. Each explicit utterance owns a subprocess; cancellation, timeout
and shutdown terminate it and remove temporary audio. The host selects profiles,
installs resources and handles transport; interfaces own playback. No browser,
chat model, paid service or automatic downloads are required. Model loading is
per utterance; live coordination remains future work.

### Neural Engine speech operations

`SpeechTranscription` (`speech.transcribe`) and `SpeechSynthesis` (`speech.speak`)
use the same request handles, exact selection, observers and cancellation as
text and vector operations. They adapt, rather than replace, the independent
speech contracts above. Given host-configured `transcriber`, `synthesizer`,
`profile` and `prepared_audio`:

```python
from miax.neural import NeuralEngine, SpeechTranscription, SpeechSynthesis
from miax.providers import ModelConnection
from miax.providers.speech import LocalTranscriptionProvider, LocalSynthesisProvider

dictation = ModelConnection("dictation", "Local dictation", "local-speech",
    LocalTranscriptionProvider({"installed-recognizer": transcriber}))
read_aloud = ModelConnection("read-aloud", "Local read-aloud", "local-speech",
    LocalSynthesisProvider(synthesizer, {"selected-voice-model": profile}))
engine = NeuralEngine({dictation.id: dictation, read_aloud.id: read_aloud})
try:
    transcript = await engine.infer(SpeechTranscription(
        dictation, "installed-recognizer", prepared_audio,
        settings={"language": "en"},
    )).result()
    clip = await engine.infer(SpeechSynthesis(
        read_aloud, "selected-voice-model", "Text selected for read-aloud",
        settings={"voice": profile.id},
    )).result()
finally:
    await engine.aclose()
    await transcriber.close()
    await synthesizer.close()
```

Transcription captures nonempty prepared mono PCM16 audio and its processing
evidence, not a microphone or encoded recording. Synthesis captures text and
returns an `AudioClip`; it neither plays audio nor invokes an assistant.
Outputs are `None` until a complete immutable `Transcript` or `AudioClip` arrives.
An empty transcript is valid for silence; missing, duplicate, malformed or
wrong-language final results fail explicitly. A terminal failure/cancellation
can retain an already produced result; check status rather than assuming output
alone implies success.

The local providers snapshot their model-resource/profile mappings. Discovery
only inspects configured availability, never loads/downloads models or starts a
worker. Their provider-model IDs identify explicit host configurations, not
attested weights; resource paths are not catalog or receipt fields. Use an exact
discovered offering with `engine.resolve(..., operation="speech.transcribe")`
or `"speech.speak"` and the corresponding operation's `from_selection()` when
using a catalog. The host must not reconfigure a shared worker in flight.

Local transcription has a fixed configured language (English by default,
matching the current Whisper adapter). Local synthesis fixes `voice`,
`speaker_id` and `length_scale` to each selected `VoiceProfile`; a conflicting
request fails instead of changing profile or silently ignoring controls.
Multiple profiles can share one synthesizer. Receipts retain fixed settings and
the transcriber's reported model; synthesis model attestation, token accounting
and monetary cost stay unknown when not reported, not invented as zero.

These backends return complete results and explicitly report streaming
unsupported: request events do not imply incremental transcription or chunked
speech. Cancellation reaches the existing owned-worker/process cleanup;
finishing one request does not close shared speech resources. The host shuts
down the engine before closing its transcribers/synthesizers. No hosted speech
service, capture/playback layer, live Voice Interaction Engine, Tool Engine,
automatic retry or product wiring is added. Text-specific spending/recovery
wrappers are not silently generalized to speech.

## Standalone development

Requires Python 3.12+. From this repository:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[http,network]'
.venv/bin/python -m unittest discover -s tests -v
```

Tests use controlled providers and HTTP transports; they do not download or
call a real model. The application consuming this library owns the lock of its
resolved third-party dependencies; this package declares compatible ranges.

Build a wheel without installing application code:

```sh
.venv/bin/python -m pip wheel --no-deps . --wheel-dir dist
```

For development through Roscoe, use Roscoe's `npm run setup:api` and
`npm run test:framework`. That installs this package in editable mode into
Roscoe's Python environment. Do not add Roscoe-specific setup to this library.

## Git workflow

Follow Git Flow with `master` for releases, `develop` as integration/default,
`feature/<name>` for development, `release/<version>` for release preparation,
and `hotfix/<name>` for released fixes. Preserve individual commits using normal
merge commits (`--no-ff`), not squash merges. See [the full workflow](docs/git-flow.md).

This repository has no submodules. When checked out as Roscoe's submodule,
commit and push framework changes first, then commit and push the updated
submodule reference in Roscoe. Its initial package version is `0.1.0`; it is
consumed from source and is not published to a package index.


## Streaming contract

`provider.stream(messages, model=...)` and
`assistant.stream_reply(history, connection_id=..., model=...)` yield text deltas.
Clean exhaustion means completion; errors (including missing completion markers
or length stops) raise safe `ModelError`s. Hosts must use `contextlib.aclosing`
and cancel/close the iterator on Stop, timeout, or early exit. Cancellation closes
the caller-owned HTTP response; it does not close the shared client. Selection is
captured when `stream_reply` is called, before background task scheduling.

Ollama streams NDJSON with its existing installed-local-model guards. Compatible
APIs stream SSE text deltas and require a `stop` finish followed by `[DONE]`.
Neither protocol supplies acknowledged cancellation; socket closure cannot
guarantee immediate remote compute termination or reversal of charges. Persistence,
observer reconnection, deadlines, output limits, and partial-turn context policy
belong to the host. Existing `complete`, `reply`, and HTTP `/chat` remain available.
No automatic retry or non-streaming fallback is performed.

## Neural Engine request lifecycle

`miax.neural` submits inference independently of its consumers:

```python
from miax.messages import Message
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

The old `InferenceTarget.complete/stream` API is removed, with no compatibility
shim. The framework tool agent now owns one handle per round and explicitly
cancels it when its own iterator closes. `AssistantRuntime` and
`ConversationRunner` require a caller-owned engine; stateless conversations
also use request handles rather than calling providers directly. Roscoe supplies
its module-provided engine. The HTTP adapter takes an explicit reply handler
and does not introduce another inference path.

## Neural capabilities, settings and provider evidence

Rich discovery requires `discover()` and `capabilities(model)`, independently
of optional operation methods such as `generate`, `embed` and `rerank`.
Non-chat providers need not implement fake chat generation; their legacy chat
model listing is empty. `TextGeneration` checks the operation, requested features and
settings before generation. Capabilities report `supported`, `unsupported` or
`unknown`; settings report `configurable`, `fixed`, `unsupported` or `unknown`.
Explicit tools or settings with unknown/unsupported capabilities fail clearly,
without omitting them. The tool agent instead chooses whether to offer its
optional tools after checking model-level support. Minimal custom chat providers
can still implement the independent conversation protocol, but cannot accept
unverifiable settings through the Neural Engine.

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
from miax.neural import ModelReference, TextEmbedding, Reranking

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

- **Ollama:** `/api/embed`, with embedding-only models included in rich
  discovery and still excluded from legacy chat lists when reported as such.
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
It stores neither credentials nor conversations.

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
from miax.neural import MatchEvidence, ModelMatcher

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

`miax.agents.TextRecovery` is an opt-in orchestrator, not a change to
`NeuralEngine.infer()` or any provider adapter. Supply an explicit attempt limit
and an explicit ordered list of permitted connections:

```python
from contextlib import aclosing
from miax.agents import RecoveryCompleted, RecoveryStarted, TextRecovery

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
Its optional `authorize(operation)` callback can wrap every captured attempt
in `BudgetedText`; changing the captured operation is rejected. The caller must
authorize the permitted connections and repeated attempts, which can incur
charges even when earlier attempts returned no output. Unknown accounting stays
unknown in every attempt's receipt. `ToolAgent`, `AssistantRuntime` and Roscoe
do not enable this workflow automatically.

## Scoped spending authorization

`miax.agents.SpendingLedger` provides opt-in policy mechanisms in a separate,
explicit SQLite file in a host-owned private directory. It does not collect
user approval or choose models. The host calls `approve(scope_id, offering_id,
amount=..., currency=..., expires_at=...)` only after approval for that exact
model/connection offering within a bounded task/session. Reapproving a cap never
resets existing charges or reservations; revocation blocks new paid reservations
without pretending outstanding remote work was refunded.

```python
from miax.agents import BudgetedText, SpendingLedger, SpendingQuote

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
