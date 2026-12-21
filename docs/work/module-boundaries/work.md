# module-boundaries

- Tier: 0
- Issue: miax-dev/roscoe-development#8
- Branch: feature/module-boundaries
- Repos: miax-framework

## Goal

Let a host load the agent runtime as a module. `AgentRuntimeModule` takes a factory called at start with the active Neural Engine and context service, because the context service only exists once its module runs. This is the framework part of the Roscoe module-boundaries work (design in `roscoe-development/docs/work/module-boundaries/design.md`, D8).

## Decisions

- The constructor takes a factory only; the old form that took a built runtime is removed (no compatibility, see AGENTS.md). It had no callers.
- The module requires `miax.neural/1` and `miax.context/1`, so the module manager starts it after them.

## Progress

- 2026-12-21: Changed `AgentRuntimeModule`, added a test that starts it with the Neural, Tool and context modules and restarts it, and documented it in `docs/python-api.md`. Framework tests pass (199).
- 2026-12-21: The module reports itself in use while an agent runs, so replacing it is refused (`module_busy`) rather than stranding the agents and the interfaces that hold the runtime.
- 2026-12-21: A replaced module's successor now takes over its tool provider id in `ToolEngineModule`, so a hot-swapped module keeps its tools; a different module still cannot take an id it does not own.

## Next

Open a pull request to `develop` (Ask: framework public API changes). Core then moves its framework submodule to this branch's commit.
