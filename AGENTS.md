# MIAX framework working agreements

Read PROJECT_CONTEXT.md, README.md, and docs/git-flow.md before changing this
repository.

- Prepare releases on `release/<version>`; start released hotfixes on
  `hotfix/<name>` from `master`. Do not create releases/tags as part of ordinary
  development.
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

These rules apply to every repository in the workspace. They are generated
from the workspace's `tools/agent-rules/shared.md`; edit them there, never
here. Why each one exists is in the workspace's `docs/standards.md`.

### Checks

- Run `just setup` once to install checkout-local hooks, then `just check`
  before saying work is done. Install `just`, `lefthook`, Bash and Python 3;
  add ShellCheck and Gitleaks for the shell and secret checks.
- Report checks that fail or cannot run. Never bypass hooks.

### Branches

- One unit of work is one `feature/<name>` branch from `origin/next`, where
  finished work collects; `develop` can lag far behind it. Work across
  repositories uses the same name in each. Preserve local changes; do not
  work on a detached checkout.
- Push your feature branch freely. When `just check` passes and the work file
  is current, merge it into `next` with `git merge --no-ff`. No need to ask.
- Never commit on, merge into, or push `develop` or `master`. The maintainer
  graduates `next` into `develop`.
- No squash merges, and never rewrite shared history.

### Show and Ask

- Record in the work file whether finished work is Show or Ask. Ask covers
  contracts between components (IPC, CLI, protocol, module manifest,
  framework public API); proposing, accepting or superseding an ADR;
  release, packaging, signing or appcast changes; security (credentials,
  permissions, entitlements, network exposure, auth); deleting or migrating
  user data; a new third-party dependency. Everything else is Show. When
  unsure, it is Ask.
- Both go to `next`. The graduation digest lists Ask work first, so the
  maintainer reviews it before it reaches `develop`.

### Commits

- Conventional Commits: `type(scope): summary`, types `feat fix docs style
  refactor perf test build ci chore revert`, subject within 100 characters.
- One coherent change per commit; explain the why in the body when it is not
  obvious. Cross-repository work adds `Requires: <repo> <branch>`; providers
  merge before consumers.
- `wip:` and `fixup!` commits are fine on a feature branch. Tidy them before
  merging into `next`: `git rebase -i --autosquash origin/next`, then
  `git push --force-with-lease` (your own feature branch only).

### Planning

- Propose a tier; the maintainer may change it. When unsure, Tier 1.
- Tier 0 (bug fix, small tweak, typo): write a one-line goal and proceed.
- Tier 1 (feature, module, architecture, library choice): research, then
  present one decision at a time with options, tradeoffs and a
  recommendation. Record the result in `docs/work/<name>/design.md`. No code
  until the maintainer approves it. If the design must change, stop and ask.

### Work files

- Each unit of work has `docs/work/<name>/work.md`: goal, decisions,
  progress, next step, issue. Start with `just work new <name> [tier]`; read
  it before resuming; update it before you stop.
- Its `- Branch:` line names the feature branch; merging into `next` is
  rejected otherwise. Use `Issue: pending` when an issue cannot be linked.
- `docs/work/STATUS.md` is generated: run `just work status`, never edit it.

### Decisions

- ADRs in `docs/decisions/` record product and technical decisions:
  architecture, contracts, data formats, key dependencies, security stance,
  platforms. Cross-repository ones live in the workspace.
- How we work is not an ADR: its rules are here, its reasons in the
  workspace's `docs/standards.md`.
- Follow accepted ADRs. If one blocks the work, stop and propose a
  superseding ADR; no workarounds. Agents propose; only the maintainer
  accepts.

### Documentation

- Update affected docs, diagrams and contracts in the same branch.
- Link to the document that owns a fact instead of restating it. Never edit
  generated files or sections by hand.
- Do not assume one operating system; shell scripts run on bash 3.2.

Workflow skills are in `.claude/skills/`: `start-work`, `resume-work`,
`self-review` and `finish-work` cover the usual flow.
<!-- END GENERATED: shared-agent-rules -->
