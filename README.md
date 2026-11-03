# MIAX framework

Reusable modular Python components for building assistants. The first slice
contains conversation composition, a local Ollama adapter, and optional shared
HTTP handling. Roscoe consumes this repository; no assistant identity or web UI
belongs here.

## Modules

- `miax.conversation`: immutable messages, installed-model metadata, the provider
  protocol, assistant composition, and provider errors. No web-framework dependency.
- `miax.ollama`: `OllamaProvider`, using a caller-owned `httpx.AsyncClient`.
  Discovers installed models with names/disk sizes, rejects remote-backed entries,
  and validates each selected model before requesting a complete response.
- `miax.http_api`: optional FastAPI chat/models/health endpoints, validation, and error
  mapping. The host supplies an assistant, identity, provider label, and any
  resource lifespan. Install the `http` extra to use it.

These are Python modules in one repository. No plugin registry, nested
submodules, separate conversation repository, or workflow engine is introduced.

## Conversation and HTTP contract

The application constructs `Assistant(provider, instructions)`. A provider
implements `list_models()` and `complete(messages, model=...)`. Every
`assistant.reply(history, model=...)` supplies its selection explicitly; no
process-wide mutable model setting, router, or automatic fallback is introduced.

- `GET /health`: application identity/provider label, not model readiness.
- `GET /models`: installed local names and `size_bytes`; an empty list is a valid
  response, while an unreachable service returns a structured provider error.
- `POST /chat`: `{ "model": "installed-name", "messages": [...] }`; response
  contains the assistant message and the selected model name.

The Ollama adapter checks `/api/tags` before each generation and inspects the
selected `/api/show` metadata to reject cloud aliases. It never pulls a missing
model. Catalog and inspection calls time out after 3 seconds; generation after
120 seconds. Missing, stale, cloud, or non-generation models fail clearly rather
than changing the model. Browser preferences and UI belong to the consumer.

## Standalone development

Requires Python 3.12+. From this repository:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[http]'
.venv/bin/python -m unittest discover -s tests -v
```

Tests use controlled providers and HTTP transports; they do not download or
call a real model. The application consuming this library owns the lock of its
resolved third-party dependencies; this package declares compatible ranges.

Build a wheel without installing application code:

```sh
.venv/bin/python -m pip wheel --no-deps . --wheel-dir dist
```

For development through Roscoe, use Roscoe's `npm run setup:api` and
`npm run test:framework`. That installs this package in editable mode into
Roscoe's Python environment. Do not add Roscoe-specific setup to this library.

## Git workflow

Follow Git Flow with `master` for releases, `develop` as integration/default,
`feature/<name>` for development, `release/<version>` for release preparation,
and `hotfix/<name>` for released fixes. Preserve individual commits using normal
merge commits (`--no-ff`), not squash merges. See [the full workflow](docs/git-flow.md).

This repository has no submodules. When checked out as Roscoe's submodule,
commit and push framework changes first, then commit and push the updated
submodule reference in Roscoe. Its initial package version is `0.1.0`; it is
consumed from source and is not published to a package index.
