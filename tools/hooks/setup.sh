#!/usr/bin/env bash
# Managed by the component workflow sync.
set -euo pipefail

if ! command -v lefthook >/dev/null 2>&1; then
  echo 'Install lefthook before running just setup.' >&2
  exit 1
fi

path=$(git config --get core.hooksPath || :)
case $path in
  "") lefthook install ;;
  .githooks)
    if [[ ! -x $path/pre-commit || ! -x scripts/render-diagrams.sh ]] ||
       [[ $(git config --local --get core.hooksPath || :) != "$path" ]]; then
      echo "Review core.hooksPath ($path) before installing lefthook." >&2
      exit 1
    fi
    # The new pre-commit configuration keeps the existing diagram check.
    git config --local --unset core.hooksPath
    if ! lefthook install; then
      git config --local core.hooksPath "$path"
      exit 1
    fi
    ;;
  *)
    echo "Review core.hooksPath ($path) before installing lefthook." >&2
    exit 1
    ;;
esac
git config --local branch.next.mergeoptions --no-ff
