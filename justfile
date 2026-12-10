# Managed by the component workflow sync.
set shell := ["bash", "-euo", "pipefail", "-c"]
set positional-arguments := true

default:
    @just --list

# Install checkout-local Git hooks. See AGENTS.md for prerequisites.
setup:
    bash tools/hooks/setup.sh

# Run local checks and supported component tests.
check:
    bash tools/check.sh

# Work files: new <name> [tier] | status | done <name>.
work *args:
    bash tools/work.sh "$@"
