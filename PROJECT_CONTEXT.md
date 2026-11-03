# MIAX framework context

Read README.md for modules, setup, tests, and packaging.

Own the reusable Python functionality consumed by Roscoe: shared types and
contracts, conversation composition, provider adapters, and common HTTP handling.
Keep assistant-specific instructions, environment configuration, runtime assembly,
and interface applications in the consuming repository.

Current language: Python 3.12+. `miax.conversation` stays independent of FastAPI;
the HTTP adapter is an optional `http` extra. Provider HTTP clients are owned by
the application and closed through its lifecycle.

Keep scope to the text-conversation implementation. No routers, paid providers,
audio, workflow engines, persistent memory, or multi-assistant host is required.
Add repositories or abstractions when a concrete need establishes their boundary.
Do not add nested submodules.

Run `python -m unittest discover -s tests -v` in an environment with this package
and its `http` extra installed. Test the actual consuming application after
changes to the shared API or packaging. A controlled provider is not evidence
of real-model inference.


## Git workflow

Use `master` for the release line and `develop` for integration and the GitHub
default branch. Normal work starts on `feature/<name>` from `develop`; release
preparation uses `release/<version>`, and released hotfixes use `hotfix/<name>`
from `master`. Preserve individual commits with normal merge commits (`--no-ff`),
not squash merges. Do not rewrite shared history or force-push. Read
AGENTS.md and docs/git-flow.md for the full lifecycle and submodule coordination.
The initial bootstrap commits remain preserved; no release/tag is implied.


## Explicit model selection

`ModelProvider` supplies discovery plus generation with a model argument.
`Assistant.reply` takes a per-request model selection. `miax.http_api` exposes
/models and requires a model in /chat. The Ollama adapter filters cloud entries
and verifies installed availability/metadata before generation. Do not infer
readiness from configuration, install/pull models, silently substitute a model,
or add a process-wide mutable selection. Preferences are a consumer/UI concern.
