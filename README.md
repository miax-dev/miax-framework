# MIAX framework

Reusable building blocks for AI applications: a Core kernel, inference, tools,
context and memory, an agent runtime, speech/audio, and optional supervision.
Consumers choose and compose the parts they need. MIAX supplies agent mechanisms
but no finished assistant, persona or interaction policy.

MIAX Framework is licensed under Apache-2.0. See [LICENSE](LICENSE) and
[NOTICE](NOTICE).

## Repository layout

```text
src/miax/            Python package: Core, capabilities and adapters
tests/               Python framework tests and controlled fixtures
supervisor/          Rust workspace
  service/           Supervisor library and default miax-supervisor binary
  launcher/          Supervisor startup and health-checked version handover
  protocol/          Language-neutral control wire contract
  server/            Local control server
  client/            Rust control client
  packages/          Package verification, installation and update mechanisms
  logging/           Shared rotating-file logging
docs/                Architecture, protocols and API reference
scripts/             Repository tooling
```

Python uses the conventional `src` layout. Import from `miax`, not `src.miax`:

```python
from miax.core import Core
from miax.neural import NeuralEngine
```

`pyproject.toml` defines the Python distribution; `supervisor/Cargo.toml`
defines the independent Rust workspace. No nested submodules are required.

## Standalone development

Python requires 3.12 or newer. From this repository:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[network]'
.venv/bin/python -m unittest discover -s tests -v
```

The base Python package has no third-party dependencies. The optional `network`
extra adds HTTPX for network providers and the local Whisper worker client.
Tests use controlled providers/transports, not real-model inference.

The Rust workspace is optional for Python-only use:

```sh
cargo test --manifest-path supervisor/Cargo.toml
```

Build a Python wheel with:

```sh
.venv/bin/python -m pip wheel --no-deps . --wheel-dir dist
```

The framework declares compatible dependency ranges; consuming products own
their resolved dependency locks. Consumer integration is separate work, not a
prerequisite for developing the framework.

## Documentation

| Document | Purpose |
| --- | --- |
| [Project context](PROJECT_CONTEXT.md) | Scope, ownership and architectural guardrails |
| [Framework architecture](docs/framework-architecture.md) | Layers, extension direction and deferred design questions |
| [Architecture diagrams](docs/architecture/README.md) | Implemented components, flows, states and known gaps |
| [Python API reference](docs/python-api.md) | Inference, tools, speech, model catalog, recovery and spending |
| [Observability](docs/observability.md) | Traces, steps, errors and the record format |
| [Speech and audio](docs/speech-and-audio.md) | Accepted capability boundaries and terminology |
| [Supervisor](docs/supervisor.md) | Rust service composition and configuration |
| [Control protocol](docs/supervisor-protocol.md) | Versioned local control messages |
| [Package catalog](docs/package-catalog.md) | Package trust, installation and update mechanisms |
| [Git workflow](docs/git-flow.md) | Branches, releases and explicitly scoped consumer integration |

Contributors should read [AGENTS.md](AGENTS.md). Keep detailed API behavior in
the reference documents rather than duplicating it in the root files.
