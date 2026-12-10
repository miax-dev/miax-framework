#!/usr/bin/env bash
# Managed by the component workflow sync.
set -uo pipefail

root=$(git rev-parse --show-toplevel) || exit 1
cd "$root" || exit 1
failed=0

# shellcheck disable=SC2317,SC2329 # invoked through step (SC2317 before 0.10)
component_checks() (
  # Git hook state must not leak into tests that create other repositories.
  vars=$(git rev-parse --local-env-vars) || exit 1
  while IFS= read -r name; do
    [[ -z $name ]] || unset "$name"
  done <<<"$vars"
  unset GIT_REFLOG_ACTION
  bash tools/check-component.sh
)

step() {
  local name=$1
  shift
  printf 'Checking %s\n' "$name"
  if ! "$@"; then
    printf 'FAILED: %s\n' "$name" >&2
    failed=1
  fi
}

skip() {
  printf 'SKIPPED: %s\n' "$1" >&2
}

if command -v shellcheck >/dev/null 2>&1; then
  scripts=()
  while IFS= read -r -d '' script; do
    [[ ! -f $script ]] || scripts+=("$script")
  done < <(git ls-files --cached --others --exclude-standard -z -- ':(glob)tools/**/*.sh')
  if [[ ${#scripts[@]} != 0 ]]; then step "workflow shell scripts" shellcheck "${scripts[@]}"; fi
else
  skip "shellcheck is not installed"
fi
step "work status" bash tools/work.sh status --check
step "component checks" component_checks
exit "$failed"
