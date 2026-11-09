# MIAX framework

Reusable modular Python components for building assistants. The first slice
contains conversation composition, local Ollama and compatible API adapters, and optional shared
HTTP handling. Roscoe consumes this repository; no assistant identity or web UI
belongs here.

See [the framework architecture](docs/framework-architecture.md) for the layered
model and where reusable parts belong.

## Modules

- `miax.conversation`: immutable messages and model/connection metadata, the provider
  protocol, assistant composition, and provider errors. No web-framework dependency.
- `miax.ollama`: `OllamaProvider`, using a caller-owned `httpx.AsyncClient`.
  Discovers installed models with names/disk sizes, rejects remote-backed entries,
  and validates each selected model before requesting a complete or streamed response.
- `miax.compatible_api`: enabled-model discovery and complete/streamed text chat
  through a caller-configured OpenAI-compatible HTTP endpoint. Keys are scoped
  to that adapter's requests and excluded from its representation. Safe errors
  distinguish authentication, usage limits, and unavailable providers/models.
- `miax.http_api`: optional FastAPI chat/models/health endpoints, validation, and error
  mapping. The host supplies an assistant, identity, and any
  resource lifespan. Install the `http` extra to use it.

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
`supervisor/packages` provides signed package catalogs, verified
HTTPS downloads, staged installation with atomic activation, rollback and crash
recovery, an installed-package inventory, and dependency/update planning; its
`miax-catalog` tool creates signing keys and signs or verifies catalogs (see
[the package catalog](docs/package-catalog.md)). `miax-launcher` under
`supervisor/launcher` starts the supervisor and switches to a newly installed
supervisor version with a health check and automatic rollback. Run the focused tests with
`cargo test --manifest-path supervisor/Cargo.toml`.

## Conversation and HTTP contract

The application constructs `Assistant(connections, instructions)`, where each
`ModelConnection(id, name, kind, provider)` has stable application-owned identity. A provider
implements `list_models()` and `complete(messages, model=...)`. Every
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
The application may replace the connection mapping after saving settings. Each
reply captures its provider before awaiting generation, so an in-flight turn
keeps its original target. Removed connections fail without fallback. Configuration
storage, credential entry, and enabled-model decisions belong to the host.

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
not implement native provider APIs, automatic retries, routing, or paid fallback.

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

## Standalone development

Requires Python 3.12+. From this repository:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[http]'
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
