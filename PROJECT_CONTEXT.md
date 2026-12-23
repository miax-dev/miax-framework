# MIAX framework context

## Purpose and ownership

MIAX provides reusable, optional building blocks for general-purpose and
single-purpose assistants. It ships mechanisms, not a required assistant shape
or product policy. Consumers own product identity, instructions, configuration, selected
components, runtime assembly, interfaces and distribution.

Core and the Supervisor must be usable with defaults and customizable through
language-appropriate mechanisms. Inheritance, composition and traits are options,
not a requirement to introduce another application controller.

Read [the framework architecture](docs/framework-architecture.md) for layers,
ownership, extension direction and unresolved lifecycle questions. Planned parts
are not instructions to implement them.

## Development boundaries

- Develop the framework independently. Consumer adoption, validation and
  submodule-pin updates are separately scoped work; do not automatically modify
  a consuming repository when framework code changes.
- During architectural development, establish responsibilities and boundaries
  before compatibility or API polish. Consumers may temporarily be out of sync.
  Do not preserve misplaced wiring or add compatibility layers merely to keep
  them operational.
- Add abstractions or repositories only when a concrete need establishes their
  boundary. Do not add nested submodules or speculative extension infrastructure.
- Do not infer permanent module membership, lifecycle ownership or reload safety
  from a component's product importance. Startup ordering is not runtime
  replacement; handover, rebinding and specialized management remain open work.

## Implementation orientation

- `miax.core` provides module composition, lifecycle and contract registration.
  Core constructs a module manager that owns the module table and composition
  state. The host can add, start, stop, remove, restart and replace individual
  module instances while the manager is running. Replacement starts the new
  instance of the same contract before unloading the current one. A failed start
  leaves the current instance in place. A module that is in use reports busy,
  and the caller retries when it is idle. Stopping or replacing one does not
  automatically stop its consumers; the host and modules own their response to
  availability changes. Startup ordering is not a handover guarantee. Package
  loading and specialized handling for fundamental modules remain open.
  A host may attach its Event Engine before startup to observe early transitions.
  The manager publishes module state changes as `miax.core.module.state/1`.
- `miax.neural` owns connections and inference requests, not conversation,
  memory, model-choice policy, budgets or agent orchestration.
- Model-facing tool messages are inference data, not execution instructions.
  The Neural Engine does not run tools; the tool loop connects the two for a
  caller-supplied model.
- `miax.event` accepts versioned events onto per-subscription queues. The host
  may add `EventEngineModule` through the module manager. Core does not construct
  the engine. Owners pull; the engine does not call handlers, acknowledge,
  retry, replay, or leave the process.
- `miax.tasks` tracks and controls all current work as tasks: parents and
  children, lanes that run in order, messages, pauses for a decision, stopping
  a subtree, schedules. It knows nothing about what the work is; notices on the
  Event Engine carry no content.
- `miax.agents` is for delegated workers only: command-line adapters for
  external agent products and internal helpers, each instruction running as a
  task, with a kept transcript and result listeners. It ships no persona, chat
  server or conversation store; the host decides how results reach the user.
  Recovery and spending controls remain explicit opt-ins.
- `miax.tools` gives each tool and each attempt its own `Identity`. Tools are
  keyed by provider and name; schema validation is replaceable. The tool loop
  (`converse`) runs a caller-supplied model until it replies, using the neural
  message types; the caller owns the conversation. The host calls `invoke`
  and may set a gate. The engine checks arguments before the function runs,
  returns ordinary failures as results, and does not open a dialog or treat
  hints as permission. An optional context-aware gate and providers receive
  host-supplied caller information; that information is not itself approval.
  Providers can be added, refreshed, and removed at
  runtime; failures are reported per provider. The module manager drains
  accepted tool calls before stopping provider modules. There is no MCP client.
- Speech providers and audio processing are reusable without application wiring.
  The host owns resources, device access, playback and live coordination.
- `miax.identity.Identity` is an immutable value wrapping a UUID or a chosen
  name; creating one needs no registry. The owner of a lifecycle owns its
  state. `IdentityRegistry` is an optional tracker (type, active/retired,
  relations) with no permissions; with a path it exclusively owns the file.
  The module id is the module's only identifier. Identities name modules,
  requests, event subscriptions, tools, calls, and later daemons, not product
  or user identity. Catalog weight evidence stays a separate fact.
- `supervisor/` is the optional Rust workspace. Its `service/` crate supplies
  the Supervisor library and default binary; runtime control, package activation
  and shutdown share the `ManagedRuntime` contract. A host may customize the
  effective package configuration at startup without rewriting its config file,
  including explicitly selected, namespace-restricted local imports alongside its
  primary package source. Import-only manifests do not require a bootstrap; the
  host owns their provenance and consent. For an import the host may reserve an
  operation ID before submission, so it can query an accepted operation even if
  its response is lost. Receipt retention is bounded, and missing receipts do not
  prove that an in-flight request was rejected. Configured auxiliary
  services (such as a database) start before and stop after the runtime.

## Behavioral guardrails

- Keep selection explicit. Do not silently substitute models, drop requested
  settings, retry inference or enable paid services.
- Keep unknown capability, identity, applied-setting and accounting evidence
  unknown. Names and sent parameters are not proof.
- Hosts own credentials, resource locations and shared transport lifetime.
  Stop active inference before closing its provider resources; never expose keys
  or upstream error bodies in public errors.
- Keep the Supervisor application-neutral and its launcher minimal. Package
  verification, explicit local-build trust and activation/rollback are defined
  in the operations documentation.
- Follow the accepted [speech/audio boundaries](docs/speech-and-audio.md).
  Discuss proposed architectural or terminology changes rather than silently
  replacing agreed boundaries.

## Documentation and workflow

- [README.md](README.md): repository layout, setup and validation entry points.
- [Python API reference](docs/python-api.md): detailed contracts and examples.
- [Observability](docs/observability.md): trace, step, error and content conventions every
  component follows.
- [Framework architecture](docs/framework-architecture.md) and
  [diagrams](docs/architecture/README.md): design and implemented structure.
- [Supervisor](docs/supervisor.md), [control protocol](docs/supervisor-protocol.md)
  and [package catalog](docs/package-catalog.md): operations contracts.
- [AGENTS.md](AGENTS.md) and [Git workflow](docs/git-flow.md): contribution rules.

Keep detailed behavior in those documents instead of repeating it here.
