# MIAX architecture diagrams

These diagrams describe what the framework **currently implements**, what is
partial or planned, and the known gaps. Open the SVGs in `rendered/` in a
browser: hover a box for its responsibility and status, click a linked box to
drill down to the next diagram or the source file.

Applications document their own composition and link here instead of
redrawing framework parts (Roscoe: [`../../../docs/architecture/`](../../../docs/architecture/README.md)).

## Visual vocabulary

| Look | Meaning |
| --- | --- |
| Green box | Implemented |
| Amber box | Partial: works, with a known limitation |
| Grey dashed box or arrow | Planned, not implemented |
| Red box, red arrow | Known gap (numbered G1, G2… below) |
| Page-shaped note with red border | Explanation of a gap |
| Hexagon | Contract (protocol or contract ID) |
| Cylinder | Data store |
| Arrow with filled diamond | Creates / owns |
| Solid arrow | Calls |
| Blue dashed arrow | Uses through a contract (resolved by Core) |
| Faint dotted arrow | Knows / imports, no call |
| Rounded box (state diagrams) | State; red = error state; black dot = initial |

Each diagram has its own legend.

## Levels and drill-down

1. **System** — [L1 MIAX system](rendered/L1-miax-system.svg): the framework's
   parts, the application that composes them, and external systems.
2. **Runtime** — [L2 MIAX runtime](rendered/L2-miax-runtime.svg): Core,
   module wrappers, contracts and capabilities inside one runtime process.
3. **Component internals**
   - [L3 Core](rendered/L3-core.svg)
   - [L3 Tool Engine](rendered/L3-tool-engine.svg)
   - [L3 Assistant runtime](rendered/L3-assistant.svg)
   - [L3 Neural Engine](rendered/L3-neural.svg)
4. **Code (generated)** — classes and members per package:
   [core](rendered/L4-core.svg), [agents](rendered/L4-agents.svg),
   [neural](rendered/L4-neural.svg), [providers](rendered/L4-providers.svg),
   [tools](rendered/L4-tools.svg), [context](rendered/L4-context.svg),
   [state](rendered/L4-state.svg), [speech](rendered/L4-speech.svg),
   [top-level miax](rendered/L4-miax.svg).

**Awareness (generated)** — who imports whom:
[packages](rendered/awareness-packages.svg),
[modules and contracts](rendered/awareness-modules.svg).

## Flows

- [Core startup](rendered/flow-core-startup.svg)
- [Core startup failure and rollback](rendered/flow-core-startup-rollback.svg)
- [Core shutdown](rendered/flow-core-shutdown.svg)
- [Reply with tools](rendered/flow-reply-with-tools.svg)
- [Reply without tool support](rendered/flow-reply-without-tool-support.svg)
- [Supervisor-managed runtime start](rendered/flow-supervisor-runtime-start.svg)
- [Explicit text recovery](rendered/flow-neural-recovery.svg)
- [Embedding and native reranking requests](rendered/flow-neural-vectors.svg)
- [Independent speech inference requests](rendered/flow-neural-speech.svg)

## States and data

- [Core](rendered/state-core.svg), [module entry](rendered/state-module.svg),
  [inference request](rendered/state-inference-request.svg),
  [tool loop](rendered/state-tool-loop.svg),
  [provider connection](rendered/state-provider-connection.svg) (mostly planned),
  [supervised runtime](rendered/state-supervised-runtime.svg)
- [Assistant state (SQLite)](rendered/data-assistant-state.svg)
- [Neural catalog (SQLite)](rendered/data-neural-catalog.svg)
- [Scoped spending ledger (SQLite)](rendered/data-spending-ledger.svg)
- [Exact Neural selection](rendered/flow-neural-selection.svg)

Model matching proposals and their caller-approved, reversible model-only
links are shown in L3 Neural and the catalog data diagram. Inference never
accepts a proposal or establishes variant equality.

## Known gaps

| ID | Gap | Where |
| --- | --- | --- |
| G1 | Framework replies use request handles, but Roscoe does not inject its module-provided engine into `AssistantRuntime(neural=...)`; it still uses a separate standalone engine. | L2, L3 assistant |

The former G2 tool-capability gap is resolved on the Neural Engine/tool-agent
path. Optional tools are offered only after capability checks; explicitly
requested unsupported or unknown tools fail before generation. Low-level
conversation transport callers still own their own tool-offering decisions.

## Not implemented yet

- Package-loaded (dynamic) modules; Core uses fixed composition only.
- Adding or removing modules while Core runs; Core hand-over between versions.
- MCP adapter, web search and tools beyond `get_current_time`; tool permissions.
- Task agents, sub-agents, parallel tasks, persistent agents, progress messages.
- Daemon and event infrastructure.
- Provider connection health states; model-choice routing; image/video operations.
- Incremental speech and live voice coordination. Complete transcription/synthesis
  and embedding/native-reranking operations are implemented.
- Automated model research, model-choice policy and approval UI. Caller-owned
  scoped grants/reservations are implemented, not a remote billing guarantee.
  Bounded opt-in exact-variant
  recovery is implemented separately from the single-execution engine.
  Uncertain identity
  proposals are implemented; approval remains an explicit caller decision.
- Proof of actual weights or honored settings when a provider does not attest
  to them; receipt fields remain unknown rather than being inferred.

## Generated diagrams: limits

- L4 shows explicit inheritance only; structural `Protocol` implementations
  are not detected.
- Private members are marked `-`, public `+`.
- The package awareness view is dense by nature; use it to check imports.

## Updating the diagrams

Hand-drawn sources are `diagrams/*.d2` (files starting with `_` are shared
style and legends). `generated/*.d2` is produced from the code. Never edit
`rendered/` or `generated/` by hand.

```sh
scripts/render-diagrams.sh          # regenerate and render (needs d2 0.9.0)
scripts/render-diagrams.sh --check  # verify everything is current (no d2 needed)
```

The pre-commit hook in `.githooks/` runs the check. Enable it once per clone
with `git config core.hooksPath .githooks`.
