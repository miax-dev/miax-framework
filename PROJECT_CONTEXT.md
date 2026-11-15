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
`miax.conversation` stays independent of FastAPI; the HTTP adapter is an
optional `http` extra. Provider HTTP clients are owned by the application and
closed through its lifecycle.

The current implementation includes text conversation. Configured OpenAI-compatible
HTTP endpoints are supported alongside local-only Ollama. No routers, implicit paid calls,
workflow engines, or multi-assistant host is required.
Add repositories or abstractions when a concrete need establishes their boundary.
Do not add nested submodules.

Run `python -m unittest discover -s tests -v` in an environment with this package
and its `http` extra installed. Test the actual consuming application after
changes to the shared API or packaging. A controlled provider is not evidence
of real-model inference.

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
interfaces own playback. Live voice remains planned. Discuss and agree proposed boundary or terminology changes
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
