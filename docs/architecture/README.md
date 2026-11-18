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

## States and data

- [Core](rendered/state-core.svg), [module entry](rendered/state-module.svg),
  [tool loop](rendered/state-tool-loop.svg),
  [provider connection](rendered/state-provider-connection.svg) (mostly planned),
  [supervised runtime](rendered/state-supervised-runtime.svg)
- [Assistant state (SQLite)](rendered/data-assistant-state.svg)

## Known gaps

| ID | Gap | Where |
| --- | --- | --- |
| G1 | `AssistantRuntime.prepare()` builds its own `InferenceTarget` from the conversation's connections; `NeuralEngine.target()` is unused, so the Neural Engine module is bypassed for replies. | L2, L3 assistant, reply flow |
| G2 | The OpenAI-compatible adapter always sends tools; there is no capability check, so an endpoint that rejects tools fails the reply. | L4 providers, reply without tool support |

## Not implemented yet

- Package-loaded (dynamic) modules; Core uses fixed composition only.
- Adding or removing modules while Core runs; Core hand-over between versions.
- MCP adapter, web search and tools beyond `get_current_time`; tool permissions.
- Task agents, sub-agents, parallel tasks, persistent agents, progress messages.
- Daemon and event infrastructure.
- Provider connection health states; model routing; non-text modalities.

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
