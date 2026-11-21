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
