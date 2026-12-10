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
   - [L3 Neural Engine](rendered/L3-neural.svg)
   - [L3 Event Engine](rendered/L3-event.svg)
4. **Code (generated)** — classes and members per package:
   [core](rendered/L4-core.svg), [neural](rendered/L4-neural.svg),
   [tools](rendered/L4-tools.svg), [audio](rendered/L4-audio.svg),
   [event](rendered/L4-event.svg),
   [Supervisor client](rendered/L4-supervisor.svg).

**Awareness (generated)** — who imports whom:
[packages](rendered/awareness-packages.svg),
[modules and contracts](rendered/awareness-modules.svg).

## Flows

- [Module manager startup](rendered/flow-core-startup.svg)
- [Module manager startup failure and rollback](rendered/flow-core-startup-rollback.svg)
- [Module manager shutdown](rendered/flow-core-shutdown.svg)
- [Replace an idle module](rendered/flow-core-module-replace.svg)
- [Supervisor-managed runtime start](rendered/flow-supervisor-runtime-start.svg)
- [Explicit text recovery](rendered/flow-neural-recovery.svg)
- [Embedding and native reranking requests](rendered/flow-neural-vectors.svg)
- [Independent speech inference requests](rendered/flow-neural-speech.svg)

## States and data

- [Core](rendered/state-core.svg), [module entry](rendered/state-module.svg),
  [inference request](rendered/state-inference-request.svg),
  [provider connection](rendered/state-provider-connection.svg) (mostly planned),
  [supervised runtime](rendered/state-supervised-runtime.svg)
- [Neural catalog (SQLite)](rendered/data-neural-catalog.svg)
- [Scoped spending ledger (SQLite)](rendered/data-spending-ledger.svg)
- [Identity registry (SQLite when a path is given)](rendered/data-identity-registry.svg)
- [Exact Neural selection](rendered/flow-neural-selection.svg)

Model matching proposals and their caller-approved, reversible model-only
links are shown in L3 Neural and the catalog data diagram. Inference never
accepts a proposal or establishes variant equality.

## Known gaps

The framework does not provide application conversation or tool-loop policies.
Explicitly requested unsupported or unknown tools fail before text generation.

## Not implemented yet

- Package discovery/loading. The manager can add, start, stop, remove, restart
  and replace supplied module instances while ready. Replacement starts the new
  instance before unloading the current one; a failed start leaves the current
  instance, and a module in use reports busy. Consumers own reconnection.
- MCP client, web search, and tools beyond `get_current_time`. A host may set a tool gate; the engine does not decide permission or open a dialog.
- Memory and context are placeholders, not APIs.
- Daemon Engine. The Event Engine is in-process queues only: no callbacks,
  acknowledgement, retry, replay, or cross-process transport.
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

`just setup` installs the checkout-local pre-commit hook, which invokes
`.githooks/pre-commit` for this check. `just check` runs it on demand too.
