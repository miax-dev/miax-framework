# MIAX framework working agreements

Read PROJECT_CONTEXT.md, README.md, and docs/git-flow.md before changing this
repository.

- Follow Git Flow: `master` for releases, `develop` for integration/default, and
  `feature/<name>` from `develop` for normal work. Do not use `main`.
- Prepare releases on `release/<version>`; start released hotfixes on
  `hotfix/<name>` from `master`. Do not create releases/tags as part of ordinary
  development.
- Preserve commits with normal merge commits (`git merge --no-ff`). Do not squash
  merge, rebase shared history, or force-push.
- A Roscoe submodule checkout can be detached. Fetch and create the appropriate
  feature branch before making framework changes; preserve any local work.
- When consumer integration is in scope, publish framework changes before
  updating the parent's pinned reference. Never stage framework source as
  ordinary parent files.
- Keep reusable functionality independent of Roscoe's identity/configuration.
  Run relevant framework checks. Consumer adoption and validation are separate
  scoped work; do not automatically edit or test consumers after framework changes.
- Keep `docs/architecture/` current. Any change to components, boundaries,
  contracts, module composition, communication/flows, states, data or
  implemented status must update the affected `diagrams/*.d2` sources, run
  `scripts/render-diagrams.sh`, and commit the rendered output in the same
  change; `scripts/render-diagrams.sh --check` must pass.
- Do not install global Git tools/hooks or change machine-wide Git settings.

## Modules, plugins and old code

- A module is a top-level component the module manager composes, such as an
  engine or a registry. The set of modules will grow; the examples are not a
  complete list. Anything smaller lives inside the module that owns it.
- A module may have its own internal plugin architecture. Tool providers are
  Tool Engine plugins: give them to the Tool Engine, never wrap them as modules
  and never make the module manager aware of their kind (no labels, roles or
  special cases). A module that owns state may expose tools on that state
  through the Tool Engine; it does not hand them to another component to register.
- If it is unclear whether something should be a module, a plugin or part of
  an existing module, ask the maintainer before implementing it.
- The project is in early development: do not keep backwards compatibility.
  When an API, import path, format or behavior changes, update every caller,
  test and document and delete the old one. Do not leave compatibility
  forwarders, aliases, deprecated paths or unused code behind.
