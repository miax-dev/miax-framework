# MIAX framework context

Read README.md for modules, setup, tests, and packaging.

Read [the framework architecture](docs/framework-architecture.md) before adding
or placing reusable parts. [The architecture diagrams](docs/architecture/README.md) show
what is implemented, what each part knows and how calls flow. MIAX assumes no single assistant shape: it provides
layered, optional building blocks for general-purpose and single-purpose
assistants, ships mechanisms rather than product choices, and keeps contracts
language-neutral so each component's language follows its role.

Own the reusable Python functionality consumed by Roscoe: shared types and
contracts, conversation composition, provider adapters, and common HTTP handling,
plus the MIAX Core kernel (`miax.core`), Neural Engine, Tool Engine and the
reusable tool agent (`miax.agents`); see the architecture's implemented
foundation section.
Keep assistant-specific instructions, environment configuration, runtime assembly,
and interface applications in the consuming repository.

Core and the supervisor must remain usable with defaults and customizable
through language-appropriate extension mechanisms. See the architecture's
[extension direction](docs/framework-architecture.md#extension-direction).
The Rust library exposes `service::run` for default service assembly and
`service::run_with` plus the `Supervisor` trait for host composition.
Default methods start a `RuntimeManager` and compose its control interface with
the optional package service. Hosts can override runtime creation or control
composition. Both control and package activation use `ManagedRuntime`, not a
concrete process manager. Launcher decoration, authorization and service cleanup
remain in the common runner; the default binary uses `DefaultSupervisor`.
Startup ordering is not runtime replacement: rebinding, handover, and specialized
management remain separate design work. Product importance must not be used by
itself to infer reload safety or lifecycle policy. The architecture preserves
those open questions without requiring their implementation during a structural
refactor.

Python components require Python 3.12+. MIAX may use different languages for
independently composed components when they meet through language-neutral
contracts; the optional Rust supervisor protocol defines a JSON wire contract.
The `miax-supervisor` binary is application-neutral: the application supplies
its TOML configuration (see docs/supervisor.md); runtime process state and
supervisor lifecycle are separate status layers (docs/supervisor-protocol.md).
Supervisor package catalogs are Ed25519-signed JSON with per-artifact SHA-256,
staged installs and journaled rollback; read [the package catalog](docs/package-catalog.md)
before changing package installation. An explicit `local_bundle_directory`
instead selects a portable unsigned local build manifest with relative files
and verified sizes/checksums; it is mutually exclusive with `catalog_url` and
never falls back to a remote source. Applications own local trust consent and
copying builds into service-readable installation storage. Local rebuild
metadata distinguishes activation, launcher health and rollback even when the
product version is unchanged. Package commands travel over the
control protocol (request `params`, pushed operation progress); the
`[packages] runtime_package` is suspended and readiness-checked around its
activation, and activating a `supervisor` package hands over to the launcher.
The service manager starts `miax-launcher` (supervisor/launcher), which runs the
current supervisor version and performs health-checked hand-over with rollback
for supervisor self-update (exit code 75 + `supervisor-switch.json`); keep the
launcher minimal and independent of the runtime (docs/supervisor.md).
`miax.conversation` and `AssistantRuntime` use an explicitly supplied Neural
Engine; neither creates a hidden inference engine or calls providers directly.
Stateless conversation and stateful assistant interactions remain separate
optional capabilities. The HTTP adapter requires an explicit engine and reply
handler; it does not select assistant composition.
Core and in-process inference need no third-party Python dependencies.
The `http` extra supplies FastAPI; `network` supplies HTTPX for network providers
and the Whisper worker adapter. Provider clients belong to the host lifecycle.

The current implementation includes text conversation. Configured OpenAI-compatible
HTTP endpoints, OpenRouter and native Gemini are supported alongside local-only Ollama. No routers, implicit paid calls,
workflow engines, or multi-assistant host is required.
Add repositories or abstractions when a concrete need establishes their boundary.
Do not add nested submodules.

Run `python -m unittest discover -s tests -v` in an environment with this package
and its `http` extra installed. Test the actual consuming application after
changes to the shared API or packaging. A controlled provider is not evidence
of real-model inference.

## Neural Engine request lifecycle

`NeuralEngine.infer(operation)` immediately submits a captured invocation and
returns a handle. The generic operation contract owns initial output, execution
and accumulation; text generation is its first implementation, not a modality
branch in the core. Result waiting, independent snapshot-then-live observers,
and explicit cancellation share that single execution. Detaching an observer
or cancelling a result waiter never cancels inference. Bounded observer queues
fail explicitly on lag and allow resubscription; no replay log or durable jobs
are implied. Engine shutdown cancels active work before host transports close.
Terminal snapshots preserve partial output, safe errors, lifecycle timing and
provider-reported identity/settings/usage/cost evidence. Unknown stays unknown;
sent parameters are not proof they were honored. Catalog selection IDs are
not actual-weight attestation.
See README.md for the API and resource-lifetime contract.

`TextEmbedding` (`text.embed`) and native `Reranking` (`text.rerank`) are
additional operations on the same handles. Embeddings preserve input indexes
and finite consistent dimensions; reranking preserves original document indexes
and real provider scores without chat/similarity fallbacks. Ollama and native
Gemini support batch embeddings; configured compatible endpoints can explicitly
declare `/embeddings` and native `/rerank` support. OpenRouter embedding discovery
is opt-in through `embedding_models`, retaining provider constraints/accounting.
Metadata discovery is independent of chat generation, so a non-chat provider
need not implement fake chat methods. No new named hosted provider, memory/tool
engine, automatic model choice or non-text budget/recovery workflow is implied.

`SpeechTranscription` (`speech.transcribe`) and `SpeechSynthesis` (`speech.speak`)
adapt the existing independent speech contracts to those same handles.
`LocalTranscriptionProvider` and `LocalSynthesisProvider` expose explicit
host-configured workers/profiles through metadata-only discovery. Transcription
takes captured `PreparedAudio`; synthesis returns an `AudioClip`. Complete
immutable results, fixed language/profile settings, safe failures, cancellation
cleanup and evidence are implemented. They do not claim streaming, infer
weight identity, store audio in the catalog or take over resource installation,
device access, playback or live voice coordination. The host stops the engine
before closing shared speech resources; standalone speech APIs remain usable.

The host can supply a `ModelCatalog` at an explicit SQLite path. Families,
models, variants and offerings have stable locally generated, externally
editable IDs and namespaced aliases. Discovery is explicit, metadata-only,
per-connection and transactional; failures do not erase prior catalog state.
Canonical model evidence can join models; names and quantization labels alone
cannot join variants. Original-variant resolution fails on uncertainty or
unavailability instead of selecting another variant.

Selection has no strict/non-strict mode. An ordered allowed-provider list
expresses exact selection (one provider) or permitted selection-time fallback
(several), always preserving model, variant and every explicit requirement.
Unspecified provider means any configured eligible offering. Unknown capability,
setting or required property is not evidence of compatibility. Authentication,
rate-limit and malformed-response errors surface without trying another
connection. There is no post-submission retry or fallback; agents own recovery.
The engine implements inference, not model tradeoff policy, spending policy,
continuous health monitoring or catalog synchronization.

The separate caller-owned `miax.agents.TextRecovery` now implements explicit
opt-in, bounded recovery across an ordered allowlist of connections. Only
transient unavailable/timeout/busy failures before any text/tool-call output
can advance; every attempt preserves the captured model/variant, input and
requirements. An exact offering cannot switch offerings. No connection starts
generation twice; cancellation, partial output, identity changes, authentication,
rate limits and malformed responses are terminal. Each attempt retains its
normal request handle and receipt. The caller owns the workflow, authorization
and budget policy; this does not add retries to `infer`, providers, ToolAgent,
AssistantRuntime or Roscoe.

Caller-owned spending mechanisms live in `miax.agents.spending`, not the
engine or model catalog. `SpendingLedger` stores explicit bounded task/session
grants per exact offering, sourced expiring per-operation quotes, atomic cost
reservations and declared request-count quotas in a separate private host-selected
SQLite file. Known-zero bounds need no paid grant; unknown price/unit is not
free. `BudgetedText` guards one quoted operation without changing request-handle
semantics; TextRecovery can opt in per attempt through its `authorize` callback.
Unknown accounting holds the bound, known actual cost reconciles it, and quote
violations retain actual evidence and block further scoped calls pending review.
The host collects approval, supplies credible bounds/quota metadata and owns
model-choice policy. No global paid-service permission, remote billing guarantee,
automatic free-model substitution or Roscoe product integration is implied.

Inference-assisted model matching is explicit and caller-reviewed.
`ModelMatcher` uses a caller-selected inference target and supplied dated
evidence to persist same/different/uncertain proposals, never to change identity
automatically. Acceptance records a reversible model-only canonical link;
stable IDs and variant/offering links remain intact. Discovery stays
inference-free. Candidate snapshots must still match at proposal persistence
and acceptance. Unknown or ambiguous variants remain unresolved, even for
approved model matches. The host owns research/tool access, source freshness,
review policy and spending authorization. Catalog schema 2 adds proposals and
approved links without discarding schema-1 records.

Ollama, configurable compatible endpoints, OpenRouter and native Gemini expose
rich discovery/capability/generation contracts. Native Gemini keeps function-call
signatures with calls for round trips. Compatible endpoint settings/tools require
explicit per-model capability configuration when not reported; Gemini tool
capability likewise remains unknown unless configured. OpenRouter disables its
implicit provider retry chain and requests parameter support; host configuration
can pin its upstream provider, quantization and data policy.

The old `InferenceTarget` API is replaced, not wrapped for compatibility.
The framework tool agent and stateless conversations use request handles;
assistant runtime requires a supplied engine. Roscoe supplies its registered
module's engine, so Core shutdown also owns assistant inference shutdown.
Wider product catalog integration remains separate work. Conversation, memory,
agent coordination and synchronization remain outside the Neural Engine.

## Approved speech and audio architecture

Before speech or audio work, read [the accepted architecture](docs/speech-and-audio.md).
It separates Speech Transcriber, Speech Synthesizer, Audio subsystem, and the
future Voice Interaction Engine. Use speech for language capabilities, audio for
signal handling, and sound for effects. The audio subsystem must provide a portable
processing baseline; device/browser enhancements can supplement it through an explicit
processing configuration. Dictation comes first, independent read-aloud follows,
and live conversation remains a later feature. `miax.audio` now provides portable
audio preparation; `miax.speech` provides transcription with an owned local
Whisper worker. Independent synthesis uses `Synthesizer`/`VoiceProfile` and a cancellable local
Piper adapter returning portable WAV audio. Hosts install resources explicitly;
interfaces own playback. Optional Neural operations adapt these contracts without
moving their ownership into the inference engine. Live voice remains planned. Discuss and agree proposed boundary or terminology changes
before replacing them; update the architecture record with an agreed replacement.


## Git workflow

Use `master` for the release line and `develop` for integration and the GitHub
default branch. Normal work starts on `feature/<name>` from `develop`; release
preparation uses `release/<version>`, and released hotfixes use `hotfix/<name>`
from `master`. Preserve individual commits with normal merge commits (`--no-ff`),
not squash merges. Do not rewrite shared history or force-push. Read
AGENTS.md and docs/git-flow.md for the full lifecycle and submodule coordination.
The initial bootstrap commits remain preserved; no release/tag is implied.


## Explicit model selection

`ModelProvider` supplies discovery plus generation with a model argument.
`Assistant.reply` takes a per-request connection ID plus model selection.
`ModelConnection` identifies the provider independently of the model name.
`miax.http_api` exposes per-connection discovery/status in /models and requires
both identities in /chat. Discovery failures do not hide healthy connections.
The host owns configuration/persistence and can atomically replace the mapping;
an in-flight reply retains its captured provider. The Ollama adapter filters cloud entries
and verifies installed availability/metadata before generation. Do not infer
readiness from configuration, install/pull models, silently substitute a model,
or add a process-wide mutable selection. Preferences are a consumer/UI concern.
The compatible API adapter requires /models and /chat/completions, scopes keys to
its own requests, and exposes only explicitly enabled chat IDs. Never return
upstream error bodies or keys in public errors. No fallback or retry is automatic.


## Streaming text

Providers expose `stream` and Assistant exposes `stream_reply` as cancellable text
iterators. Clean exhaustion alone means completion; malformed/truncated streams
and non-stop finish reasons raise safe errors. Always close iterators on early
exit; cancellation closes the upstream HTTP response without closing the shared
client. Capture connection identity before scheduling work. Hosts own persistence,
partial history policy, generation deadlines, and observation/reconnection. Keep
complete-response contracts available; never retry/fallback automatically.
