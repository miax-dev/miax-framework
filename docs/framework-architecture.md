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
  Roscoe is the reference example.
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

The current Core has a public Python class and fixed module composition. The
Rust supervisor provides a library, composable controller traits, and a default
binary. `service::run` uses the default controller composition;
`service::run_with(path, &supervisor)` accepts a host's `Supervisor` implementation.
Its default methods create the standard runtime and controller; hosts can
specialize either. Runtime control, package activation and shutdown depend on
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
- The contract registry already offers scoped registration/withdrawal
  subscriptions and replays existing providers. Active module loading,
  replacement, and a complete handover protocol remain unimplemented. They
  stay the module manager's future responsibility.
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
  lossless reload or recovery. Handover, interruption, rollback, and failure
  behavior require explicit design.

The in-process Event Engine is an optional module. Do not add a daemon
engine, callbacks, acknowledgement, retry, replay, cross-process transport,
a durable product-identity store, a generic reload mechanism, or speculative
extension infrastructure merely to reorganize consumer code.

## Implemented foundation

- **MIAX Core** (`miax.core`) is the kernel. Modules declare versioned contract
  IDs (`name/N`) they provide, require and optionally use; a contract registry
  wires implementations. Core constructs a module manager that owns the module
  table and the composition state (`stopped`, `starting`, `ready`, `stopping`).
  The host calls `add`, `module`, `start`, `stop`, and `status` on that
  manager. Core does not forward them. The manager starts modules in
  dependency order, rolls back started modules on failure, and stops in
  reverse. It is not itself a module. Composition is fixed today. Package
  loading, adding or removing a module while the composition is ready, and
  module hand-over stay the manager's future work and are not implemented.
  Core owns an identity registry and a contract registry. The manager uses
  both. It mints a `miax.core.module/1` authority for every module that does
  not bring one, and it releases that module's registrations on stop. A
  supplied identity must be an active authority of that type in Core's
  registry. The host-chosen module name remains the composition key. The
  manager does not replace either registry.
- **Identity registry** (`miax.identity`) mints opaque identities for an
  accountable authority. Types use the `name/N` grammar and record the
  registrar, whether instances may issue further identities, and whether
  instances must outlive the process. A path saves the root, types, issuances,
  and named relations; without one, durable types can be registered but not
  issued. The constructor creates one root authority, or reopens the saved one.
  Subjects cannot register types or issue identities. `issued_by` lists what an
  authority issued. `relate` records a link and does not change the issuer.
  Resolve reports both active and retired identities. Retire is limited to the
  issuer and cascades to identities that issuer minted. This is component
  identity for modules, requests, catalog rows, spending grants, event
  subscriptions, tools, calls, and later daemons. It is not product or user identity.
- **Event Engine** (`miax.event`, `miax.event/1`) accepts versioned events and
  leaves each one on the matching subscription's queue. The host adds
  `EventEngineModule` through the module manager. Core does not construct or
  own the engine. An active authority registers an event type using the
  `name/N` grammar. The same definition may be registered again; a different
  definition is a conflict. Matching is exact: there is no type hierarchy and
  no prefix filter. An event carries schema version 1, a JSON payload with no
  live objects, and an existing active origin identity. The engine does not
  mint a publisher or subscriber identity. `subscribe` mints
  `miax.event.subscription/1` for an authority that is already active, with
  `can_issue` false and `durable` false. If that type is already registered
  with those flags, the first registrar remains. Cancel retires that
  subscription only. Retiring the subscriber cascades through the identity registry.
  `publish` returns when every matching active subscription has accepted the
  event. It does not call a handler and it does not wait for `pull`. Each
  subscription has its own bounded queue, 64 events by default. A full queue
  clears that subscription, leaves one lag error, and retires it. Other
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
  process-local, not durable jobs or an orchestration system. Each `infer`
  mints a `miax.neural.request/1` identity and retires it when the request
  reaches a terminal state. Lifecycle timing
  and provider evidence receipts are implemented, with unknown accounting and
  unconfirmed settings represented honestly. The host can supply a persistent
  SQLite catalog of families/models/variants/offerings with editable IDs/aliases.
  Generated catalog row ids and spending grant ids are identities when the host
  passes a saved registry; the catalog identity column remains weight evidence.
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
  `miax.tools.provider/1`. On start the module binds Core's identity registry.
  The provider module sets its module authority on the provider, and the engine
  issues each accepted tool as `miax.tools.tool/1` from that authority.
  Instances cannot issue identities and are not durable. If that type, or
  `miax.tools.call/1`, is already registered with those flags, the first
  registrar remains. A type that can issue or is durable is refused. The tool
  name is the invocation key, 1-64 characters of letters, digits, `_`, and `-`.
  A tool identity is minted separately. The same provider may register the same
  definition again and keep that identity. A changed definition retires the old
  identity and issues a new one. Two providers using one name is a conflict:
  the second tool is refused and the first stays. `specs()` reads this
  registry. Schemas that use `$ref`, `anyOf`, `oneOf`, `allOf`, or `not` are
  refused. Accepted schemas are objects whose properties are string, number,
  integer, boolean, array, or object, with required, enum, and
  additionalProperties. A registered tool can produce a `ToolSpec` from the
  shared message type. `invoke` checks arguments before the function runs. The
  host may set a gate that sees the registered tool, the checked arguments, and
  the call identity. Denial is an error result. With no gate, calling `invoke`
  is the host's decision. The engine does not open a dialog. Hints
  (`read_only`, `destructive`, `idempotent`, `open_world`) are data. The engine
  does not treat them as permission. Every attempt on a known tool mints
  `miax.tools.call/1`, links it to the tool with `invokes`, and retires that
  identity when the attempt finishes. Results use a code: `ok`, `unknown_tool`,
  `invalid_arguments`, `denied`, `timed_out`, or `failed`. Ordinary failures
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

There is no preassembled assistant, conversation runner, automatic tool loop,
chat HTTP app, or assistant database. The application assembles the building
blocks and owns those choices. `miax.memory` and `miax.context` are placeholders;
whether they become one capability is open. Component identity is the
registry in `miax.identity`, not product or user identity. Pass a path when
issuance must survive the process.
