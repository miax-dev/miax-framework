# MIAX framework working agreements

Read PROJECT_CONTEXT.md, README.md, and docs/git-flow.md before changing this
repository.

- Prepare releases on `release/<version>`; start released hotfixes on
  `hotfix/<name>` from `master`. Do not create releases/tags as part of ordinary
  development.
- Use normal merge commits (`git merge --no-ff`); never squash merge.
- A submodule checkout can be detached. Fetch and create the appropriate
  feature branch before making framework changes; preserve any local work.
- When consumer integration is in scope, publish framework changes before
  updating the parent's pinned reference. Never stage framework source as
  ordinary parent files.
- Keep reusable functionality independent of consumer identity and configuration.
  Run relevant framework checks. Consumer adoption and validation are separate
  scoped work; do not automatically edit or test consumers after framework changes.
- Keep `docs/architecture/` current. Any change to components, boundaries,
  contracts, module composition, communication/flows, states, data or
  implemented status must update the affected `diagrams/*.d2` sources, run
  `scripts/render-diagrams.sh`, and commit the rendered output in the same
  change; `scripts/render-diagrams.sh --check` must pass.
- Do not install global Git hooks or change machine-wide Git settings.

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

## Observability

- Follow [docs/observability.md](docs/observability.md): record steps with
  `miax.observe.span`, give expected failures a stable code, catch unexpected
  exceptions only at boundaries, guard background tasks, and never put
  prompts, replies, tool data or secrets in records. Framework code never
  configures logging.

<!-- BEGIN GENERATED: shared-agent-rules -->
## Shared development workflow

- Run `just setup` once to install checkout-local hooks, then `just check` to
  run supported checks. Install `just`, `lefthook`, Bash and Python 3; add
  ShellCheck and Gitleaks for the shell and secret checks.
- Read the component's README, project context and relevant decisions before
  editing. If present, read `docs/context.md` and the current work file.
- Develop on `feature/<name>` from `develop`, not on a detached checkout or on
  `next`, `develop`, or `master`. Preserve local changes and use the same
  feature name across components for coordinated work.
- Use Conventional Commits and keep changes coherent. On a feature branch,
  temporary `wip:` or `fixup!` commits are fine; tidy them before integration.
  Do not squash merge or rewrite shared history.
- Keep the goal, decisions, progress, next action and issue in
  `docs/work/<name>/work.md`. The `- Branch:` line names the feature branch.
  Use `Issue: pending` when the issue cannot be linked yet.
- For a small fix, write the goal and proceed. Discuss a feature, architectural
  change or library choice first and get design approval before implementing it.
  Only the maintainer accepts or supersedes a decision record.
- **Show:** run the local checks, update the work file, then request approval
  to merge into `next` with `--no-ff`. Graduation from `next` to `develop` is
  one pull request with a digest for human review.
- **Ask:** go directly to a pull request against `develop` for interface or
  contract changes, decision acceptance or supersession, release or signing
  changes, security, user data deletion or migration, and new third-party
  dependencies. If unsure, treat it as Ask. Wait for human review.
- Push feature branches freely. Get explicit approval before pushing or
  merging into `next`, `develop`, or `master`. Do not bypass hooks.
- Update affected documentation and contracts with the change. Report checks
  that fail or cannot run. Keep shared tooling usable across platforms.

Workflow skills are in `.claude/skills/`. Use `start-work`, `resume-work`,
`self-review`, and `finish-work` for the usual flow.
<!-- END GENERATED: shared-agent-rules -->
