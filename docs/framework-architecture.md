# MIAX framework architecture

Status: agreed direction. It defines where reusable parts belong; it is not a
plan to build every part now. Parts are built when an assistant needs them,
placed in the correct layer and free of assistant-specific choices.

## Purpose

MIAX is a reusable framework for building AI assistants that can differ in
architecture, behaviour, personality and purpose. It does not assume one
assistant shape. It provides independent building blocks along two separate
choices: what an assistant can do (capabilities) and how it runs (hosting and
operations). An assistant is the set of blocks it selects plus its own identity.

## Assistant kinds

- **General-purpose (multi-purpose) assistants** serve many kinds of purpose and
  must be dynamic and evolvable. They warrant the full set of mechanisms:
  dynamic composition, a supervisor, a session helper and package updates.
- **Single-purpose (specialised) assistants** serve one purpose or a related
  subset of purposes. They select only the parts they need and may use fixed
  composition without any operations layer, for example a minimal watch
  assistant, or a home-control assistant run by its host platform's own
  supervisor that receives delegated instructions from another assistant.

## Layers

```mermaid
flowchart TB
  A["Application: identity, purpose, chosen parts, policies, branding, distribution"]
  subgraph MIAX
    O["Operations (optional): supervisor, session helper, package updates, start rules"]
    H["Hosting (choose one): embedded library, or standalone runtime with control API"]
    C["Capabilities (each optional): inference, tools, speech, audio, events; other capabilities may be added later"]
    K["Kernel: module system, fixed or dynamic composition"]
    T["Contracts: language-neutral definitions and protocols"]
  end
  A --> O & H & C
  O --> H --> K --> T
  C --> T
```

## Structural rules

1. **Contracts are language-neutral.** Definitions and protocols are specified
   as schemas and protocols so components in different languages implement the
   same contracts. Each component's language follows its role.
2. **The same modules support two composition modes.** Fixed composition lists
   modules in application code; dynamic composition loads packages into the
   module manager. Dynamic loading is an optional layer, not a requirement.
3. **The runtime belongs to the framework.** It hosts whatever composition the
   application supplies.
4. **Operations parts can be used separately.** A supervisor can run without an
   updater or start on login or on demand instead of at boot; the supervisor
   and session helper are each optional.
5. **The framework ships mechanisms, not product choices.** It has no default
   boot start, catalogue, update channel or required module list; the
   application decides these.
6. **Package hierarchy expresses ownership.** Components can share data types
   or use other components where their responsibilities require it. There is no
   fixed Python import matrix.

## Ownership

| MIAX owns | The application owns |
| --- | --- |
| Contracts, protocols and the module system | Product identity, personality, instructions and purpose |
| The runtime and both composition modes | Which parts it uses and how they are composed |
| Optional capabilities and their adapters | Policies such as start rules, update channels and required modules |
| Optional hosting and operations components | Configuration defaults, data locations and catalogue contents |
| Client libraries for its protocols | Branding, user interfaces, packaging and distribution |

A part belongs in MIAX when it is a general mechanism with no product choices
built in, even if only some assistants use it.

## Extension direction

Core and the supervisor are reusable building blocks, not only fixed
executables. Consumers should be able to use default behavior with minimal
configuration or specialize behavior through language-appropriate mechanisms.
Inheritance, composition, and traits are mechanisms to choose according to the
component and language; no single mechanism is required of every consumer.
Keep the default implementations usable independently of consumer extensions.
Here, "application" means the consuming product and its choices, not a required
third controller alongside Core and the supervisor.

The current Core has a public Python class and can change supplied module
instances while running. The
Rust supervisor provides a library, composable controller traits, and a default
binary. `service::run` uses the default controller composition;
`service::run_with(path, &supervisor)` accepts a host's `Supervisor` implementation.
Its default methods create the standard runtime and controller; hosts can
specialize either or customize the effective package configuration without
rewriting the file. Runtime control, package activation and shutdown depend on
the `ManagedRuntime` contract rather than a concrete process manager.
Shared service mechanisms and launcher decoration remain in the runner.
These hooks do not imply every desired customization point or
dynamic lifecycle is already implemented.

### Deferred dynamic-operation considerations

These considerations preserve design questions, not implementation requirements
for an initial structural refactor:

- Startup dependency ordering and adapting a running composition are different
  concerns. A provider can appear after its consumer, disappear, or be replaced
  by another instance or version.
- The contract registry offers scoped registration/withdrawal subscriptions
  and replays existing providers. The manager can stop, restart, and replace
  supplied module instances. Replacement starts the new instance before
  unloading the current one. Package loading remains unimplemented.
- Product classifications such as mandatory, essential, optional, or fundamental
  do not alone establish lifecycle ownership, reload eligibility, continuity
  requirements, or the need for tighter Core integration.
- Common discovery and specialized management can coexist. A shared registry
  with different management paths and separate management collections with
  common discovery are alternatives; neither is selected here.
- Scoped availability observation could avoid global notification noise.
  Observing the availability of an event capability must not require that same
  capability to be available first; the exact bootstrap mechanism is open.
- Stable handles and explicit consumer rebinding are alternatives. Neither
  automatically preserves subscriptions, in-flight operations, exclusive
  resources, or compatibility when a provider changes.
- Persistent data can support reconstruction, but is not a guarantee of
  lossless reload or recovery. Migration of in-flight work and automatic
  consumer rebinding remain open.

The in-process Event Engine is an optional module. Do not add a daemon
engine, callbacks, acknowledgement, retry, replay, cross-process transport,
a durable product-identity store, or speculative extension
infrastructure merely to reorganize consumer code.

## Implemented foundation

- **MIAX Core** (`miax.core`) is the kernel. Modules declare versioned contract
  IDs (`name/N`) they provide, require and optionally use; a contract registry
  wires implementations. Core constructs a module manager that owns the module
  table and the composition state (`stopped`, `starting`, `ready`, `stopping`).
  The host calls `add`, `module`, `start`, `stop`, and `status` on that
  manager. Core does not forward them. The manager starts modules in
  dependency order, rolls back started modules on failure, prepares active
  modules for shutdown before releasing resources, and stops in reverse.
  It is not itself a module. The host can add, start, stop, remove, restart,
  and replace individual instances while ready. `replace_module` starts the
  new instance of the same module id and the same provided contracts before
  unloading the current one. `first()` keeps returning the current
  implementation until that start succeeds. A failed start withdraws only
  what the new instance registered and leaves the current instance in place.
  A module whose `in_use()` is true raises `module_busy` before the replacement
  starts; the caller retries when it is idle. Other modules remain running and
  can observe the new registration and, only then, withdrawal of the current
  one. The host or module owns reconnection and availability policy.
  Replacement does not migrate in-flight work or rebind consumers.
  `restart_module` still stops before it starts, and package loading remains
  open.
  Core owns only the contract registry and the manager. The manager releases a
  module's registrations on stop. The host-chosen module id is the module's
  only identifier; `ModuleContext.identity` is `Identity(module_id)`. When an
  Event Engine is provided or explicitly attached, the manager publishes
  subsequent module state changes as `miax.core.module.state/1`; attachment
  before startup permits observing early transitions without replay. Publication
  failures are logged and never change the lifecycle.
- **Observability** (`miax.observe`) carries trace context in context
  variables and records timed steps in the shared JSON-lines
  [record format](contracts/observe-record-v1.md), with secret redaction,
  background-task guards and opt-in content records. The module manager, Task
  Engine, tool loop, Neural Engine, Tool Engine and agents record their steps.
  It produces records through standard `logging` and never configures it; the
  host decides where records go. See [observability](observability.md).
- **Identity** (`miax.identity`) is a value, not a service. `Identity` wraps a
  UUID (`Identity.new()`) or a caller-chosen name of 1-256 characters. It is
  immutable, hashable and needs no registry, so a component labels its
  requests, subscriptions, tools and calls without shared state. The object
  that owns a lifecycle (request, subscription, tool call) owns its state.
  `IdentityRegistry` is optional and only for identities that need tracking,
  saving or linking: it records a `name/N` type, an active/retired state and
  named relations. Retire is idempotent and does not cascade; `forget` deletes.
  It grants no permissions. With a path it owns that SQLite file exclusively
  (a second open fails with `in_use`) and changes memory only after the write
  commits. This is component identity, not product or user identity.
- **Event Engine** (`miax.event`, `miax.event/1`) accepts versioned events and
  leaves each one on the matching subscription's queue. The host adds
  `EventEngineModule` through the module manager. Core does not construct or
  own the engine. A registrar `Identity` registers an event type using the
  `name/N` grammar. The same definition may be registered again; a different
  definition is a conflict. Matching is exact: there is no type hierarchy and
  no prefix filter. An event carries schema version 1, a JSON payload with no
  live objects, and an origin `Identity`. `subscribe` returns a subscription
  with its own new identity for the given subscriber. The subscription owns
  its lifecycle: `cancel` is idempotent, removes it from the engine and wakes a
  waiting `receive`, which then raises `cancelled` once the queue is drained.
  `publish` returns when every matching active subscription has accepted the
  event. It does not call a handler and it does not wait for `pull`. Each
  subscription has its own bounded queue, 64 events by default. A full queue
  clears that subscription, leaves one lag error, and ends it. Other
  subscribers and the publisher continue. `pull` is synchronous and
  non-blocking. There is no daemon, callback, acknowledgement, retry, replay,
  or cross-process transport. Inference observation stays on the request
  handle.
- **Neural Engine** (`miax.neural`, `miax.neural/1`) owns model connections and
  active inference requests. `infer(operation)` submits immediately and returns
  a handle for results, independent snapshot-then-live observation and explicit
  cancellation. Extensible operations own output accumulation; `TextGeneration`
  captures a provider/model/input and adapts complete or streamed text/tool
  output. Slow observers fail explicitly without stalling execution. Shutdown
  awaits upstream cleanup before closing shared transports. Handles are
  process-local, not durable jobs or an orchestration system. Each handle's
  `id` is a new `Identity`; the handle owns its lifecycle. Lifecycle timing
  and provider evidence receipts are implemented, with unknown accounting and
  unconfirmed settings represented honestly. The host can supply a persistent
  SQLite catalog of families/models/variants/offerings with editable IDs/aliases.
  Explicit discovery and preflight resolution preserve exact model/variant and
  constraints; an ordered provider list permits only selection-time provider
  choice. There is no generic strict mode, model substitution or automatic
  post-submission retry. Capability/settings checks and Ollama, compatible,
  OpenRouter and native Gemini adapters implement the initial text scope.
  An optional `ModelMatcher` uses caller-selected inference and supplied dated
  evidence to propose same/different/uncertain model identities. The caller
  explicitly accepts or rejects proposals; accepted model-only links are
  reversible and preserve IDs. Snapshots reject stale judgments, and no
  variant equivalence is inferred. Discovery never runs matching inference.
  Catalog synchronization, research and model tradeoff policy stay external or
  follow-up work. Caller-owned recovery is a separate inference mechanism.
  Provider disclosures do not prove weight identity
  or that unacknowledged settings were applied.
- **Model evidence** (`miax.neural.knowledge`) is an optional caller-owned
  SQLite store for attributed, dated observations and estimates by model and
  task area. Callers supply source weights and the ageing half-life; conflicting
  evidence remains visible. Explicit outcome feedback and its evidence commit
  atomically. It does not discover models, run inference, choose models, or
  assert model identity.
- **Model selector** (`miax.neural.selection`) is an opt-in caller-owned
  mechanism using supplied eligibility facts and evidence estimates. It
  neither runs inference nor collects spending approval; the caller owns
  policy, submission and any failover.
- **Embedding and reranking operations** (`miax.neural.vectors`) reuse the
  generic request lifecycle and exact catalog selection. Typed immutable vector
  and relevance-score events preserve input indexes and provider evidence.
  Rich discovery no longer requires chat-generation methods. Ollama, native
  Gemini, compatible endpoints and opt-in OpenRouter support embeddings;
  configured compatible native `/rerank` endpoints supply real ranking scores.
  Unknown capability, invalid dimensions/indexes and incomplete output fail
  explicitly. No research tools, memory engine or new hosted-provider rollout
  is required.
- **Speech operations** (`miax.neural.speech`) use ordinary request handles and exact selection. Piper and whisper.cpp
  implement the provider contracts directly, exposing host-configured resources with
  metadata-only availability and fixed language/voice settings. Prepared PCM
  becomes a final `Transcript`; selected text becomes a final `AudioClip`.
  Cancellation reaches existing Whisper/Piper cleanup without closing shared
  host resources. No fake streaming, device handling, hosted service or live
  Voice Interaction Engine is implied; speech remains independently usable.
- **Tool Engine** (`miax.tools`, `miax.tools/1`) discovers and executes a named
  tool. The host decides whether a model's tool call becomes `invoke`. There is
  no agent loop, and neither engine calls the other. Providers register under
  `miax.tools.provider/1`. Each accepted tool gets a new `Identity`. Tools are
  keyed by provider id and name (1-64 characters of letters, digits, `_`, and
  `-`), so providers such as MCP servers may reuse names; an ambiguous name
  needs `provider=` at invocation. The same provider may register the same
  definition again and keep that identity. A changed definition gets a new one.
  `specs()` reads this registry and returns immutable records whose schemas are
  copies. Schemas go through a replaceable `SchemaValidator`; the default
  `BasicSchemaValidator` enforces a small subset and refuses every keyword it
  does not enforce. The Tool Engine does not import the Neural Engine;
  converting a registered tool into a model-facing `ToolSpec` is the host's
  job. `invoke` validates a detached copy of the arguments before the function
  runs. The host may set a gate that sees the registered tool, its own copy of
  the checked arguments, and the call identity. A separate optional
  context-aware gate and scoped providers can also receive host-supplied
  invocation context. It describes the caller and inputs but is not proof of
  user approval. Denial is an error result. If
  the tool is replaced or removed while the gate waits, the result is
  `changed` and nothing runs. With no gate, calling `invoke`
  is the host's decision. The engine does not open a dialog. Hints
  (`read_only`, `destructive`, `idempotent`, `open_world`) are data. The engine
  does not treat them as permission. Every attempt has its own call identity. Results use a code: `ok`, `unknown_tool`,
  `ambiguous_tool`, `invalid_arguments`, `denied`, `changed`, `timed_out`, or
  `failed`. Ordinary failures
  are results. Timeout defaults to 30 seconds and result text to 16,000
  characters. `NativeTools` hosts in-process functions. `get_current_time` is
  marked read-only. An MCP adapter remains a later provider. The tool engine
  does not publish events. Text generation understands model-facing tool
  messages, not this registry.
- **Recovery and spending** (`miax.neural.recovery`, `miax.neural.budget`) are
  optional caller-owned inference utilities.
  Optional `TextRecovery` owns separate, bounded attempts across explicitly
  permitted connections. Only transient failures before any output may advance;
  exact identity/input/requirements remain fixed and every attempt's handle,
  output and receipt remain accessible. It does not execute tools, enforce a
  spending policy by default or enable itself automatically. Its optional
  authorization hook accepts a caller-supplied guard for the captured operation;
  recovery does not depend on spending.
  Caller-owned `SpendingLedger` and `BudgetedText` add explicit scoped paid
  grants, sourced quote/declared-quota checks and atomic reservations in a
  separate private SQLite store. Unknown accounting retains the bound; actual
  overruns are recorded and block further admission. Recovery can opt in per
  attempt. The host collects approval and supplies pricing/quota facts; these
  mechanisms neither choose substitute models nor guarantee a provider's bill.
- **Audio** (`miax.audio`) owns audio payload types and FFmpeg preparation.
  It does not own microphone or playback devices.
- **Supervisor client** (`miax.supervisor.client`) speaks the local control
  protocol independently of any consuming application.

- **Task Engine** (`miax.tasks`) tracks and controls all current work:
  replies, delegated agents, background jobs and scheduled work. Tasks have
  parents and children; a lane runs its tasks one at a time, while different
  lanes run concurrently. Work can be sent messages, paused for a decision and
  stopped with its children. Lifecycle notices go to the Event Engine without
  content; progress reports stay in-process. The engine knows nothing about
  what the work is.
- **Tool loop** (`ToolEngine.converse`): the model answers, the tools it asks
  for run, the results go back, until it replies. The caller passes the model
  (`miax.neural.NeuralModel` or anything with `generate`), the messages and
  which tools to offer, and keeps the conversation itself.
- **Agents** (`miax.agents`) are delegated workers only: external agent
  products (Claude Code, Codex, GitHub Copilot CLI, OpenHands) driven through
  command-line adapters, and internal helpers that run the tool loop with their
  own instructions. Each instruction runs as a task, so delegations are listed
  and stopped like other work; listeners hear each result so it can be reported
  where it was asked for. Agent tools let a model delegate, steer, read and
  stop delegations.

There is no preassembled assistant persona, conversation policy, chat HTTP app,
or assistant database. The application assembles the building blocks and owns
those choices. Component identity is the
`Identity` value in `miax.identity`, not product or user identity. Use an
`IdentityRegistry` with a path only when identities must be tracked across
processes.
