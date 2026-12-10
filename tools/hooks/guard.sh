#!/usr/bin/env bash
# Managed by the component workflow sync.
# Git hook checks, run by lefthook (see lefthook.yml).
#
#   guard.sh pre-commit          branch guard, workspace pins, large files
#   guard.sh secrets             secret scan of staged changes (gitleaks)
#   guard.sh commit-msg <file>   Conventional Commits format
#   guard.sh pre-merge-commit    merge rules for protected and integration branches
#   guard.sh pre-push            run the checks when new commits are pushed
#
# Settings live in tools/hooks/config.sh, which the project owns. Environment
# variables with the same names override it. HOOKS_ALLOW_PROTECTED=1 lets a
# person commit or merge on a protected branch. Agents must not set it.
set -euo pipefail

start_dir=$PWD
root=$(git rev-parse --show-toplevel)
cd "$root"

# Keep environment overrides, read the project's config, then apply defaults.
env_protected=${PROTECTED_BRANCHES-} has_protected=${PROTECTED_BRANCHES+1}
env_integration=${INTEGRATION_BRANCH-} has_integration=${INTEGRATION_BRANCH+1}
env_work=${REQUIRE_WORK_FILE-} has_work=${REQUIRE_WORK_FILE+1}
env_limit=${LARGE_FILE_LIMIT-} has_limit=${LARGE_FILE_LIMIT+1}
env_push=${RUN_CHECK_ON_PUSH-} has_push=${RUN_CHECK_ON_PUSH+1}
config=${HOOKS_CONFIG:-tools/hooks/config.sh}
if [[ -f $config ]]; then
  # shellcheck source=/dev/null
  . "$config"
fi
[[ -n $has_protected ]] && PROTECTED_BRANCHES=$env_protected
[[ -n $has_integration ]] && INTEGRATION_BRANCH=$env_integration
[[ -n $has_work ]] && REQUIRE_WORK_FILE=$env_work
[[ -n $has_limit ]] && LARGE_FILE_LIMIT=$env_limit
[[ -n $has_push ]] && RUN_CHECK_ON_PUSH=$env_push
PROTECTED_BRANCHES=${PROTECTED_BRANCHES-main master develop}
INTEGRATION_BRANCH=${INTEGRATION_BRANCH-next}
REQUIRE_WORK_FILE=${REQUIRE_WORK_FILE-1}
LARGE_FILE_LIMIT=${LARGE_FILE_LIMIT-1048576}
RUN_CHECK_ON_PUSH=${RUN_CHECK_ON_PUSH-1}

fail() {
  echo "✗ $*" >&2
  exit 1
}

current_branch() {
  git symbolic-ref --short -q HEAD || true
}

is_protected() {
  local b
  for b in $PROTECTED_BRANCHES; do
    [[ $1 == "$b" ]] && return 0
  done
  return 1
}

is_integration() {
  [[ -n $INTEGRATION_BRANCH && $1 == "$INTEGRATION_BRANCH" ]]
}

allowed() {
  [[ ${HOOKS_ALLOW_PROTECTED:-} == 1 ]]
}

is_wip() {
  case $1 in
    "wip:"* | "fixup! "* | "squash! "* | "amend! "*) return 0 ;;
  esac
  return 1
}

# `just check` when the project has a justfile, else tools/check.sh.
run_check() {
  if command -v just >/dev/null 2>&1 && [[ -f justfile || -f Justfile ]]; then
    just check
  elif [[ -f tools/check.sh ]]; then
    bash tools/check.sh
  else
    echo "! No justfile or tools/check.sh; checks skipped." >&2
  fi
}

merge_in_progress() {
  [[ -f $(git rev-parse --git-path MERGE_HEAD) ]]
}

# What is being merged. A conflicted or --no-commit merge leaves MERGE_HEAD
# and MERGE_MSG and is finished by `git commit` (pre-commit hook). A clean
# merge runs pre-merge-commit before either file exists; git then exposes
# the merge arguments only in GIT_REFLOG_ACTION ("merge <commit>...").
merge_source_arg() {
  local msg
  msg=$(git rev-parse --git-path MERGE_MSG)
  if merge_in_progress && [[ -f $msg ]]; then
    sed -n "s/^Merge \(remote-tracking \)\{0,1\}branch '\([^']*\)'.*/\2/p" "$msg" | head -n 1
  elif [[ ${GIT_REFLOG_ACTION:-} == "merge "* ]]; then
    echo "${GIT_REFLOG_ACTION#merge }"
  fi
}

merge_head() {
  local file arg
  file=$(git rev-parse --git-path MERGE_HEAD)
  if [[ -f $file ]]; then
    [[ $(wc -l <"$file" | tr -d ' ') -le 1 ]] || fail "Merge one branch at a time into $INTEGRATION_BRANCH."
    head -n 1 "$file"
    return
  fi
  arg=$(merge_source_arg)
  [[ -n $arg && $arg != *" "* ]] || fail "Merge one branch at a time into $INTEGRATION_BRANCH."
  git rev-parse --verify -q "$arg^{commit}" || fail "Cannot resolve the merged commit '$arg'."
}

# The merged branch name, when the merge names a branch rather than a commit.
merged_branch_name() {
  local arg
  arg=$(merge_source_arg)
  [[ -n $arg ]] || return 0
  if git show-ref -q --verify "refs/heads/$arg"; then
    echo "$arg"
  elif git show-ref -q --verify "refs/remotes/$arg"; then
    echo "${arg#*/}"
  fi
}

check_branch() {
  local branch
  branch=$(current_branch)
  [[ -n $branch ]] || return 0
  if is_protected "$branch"; then
    allowed && return 0
    fail "Do not commit on $branch. Work on a feature branch (see AGENTS.md)."
  fi
  if is_integration "$branch"; then
    # Finishing a conflicted or --no-commit merge skips pre-merge-commit.
    if merge_in_progress; then
      check_merge_into_integration
      return 0
    fi
    fail "$branch only receives merges of finished feature branches. Commit on a feature branch."
  fi
}

check_large_files() {
  local path size
  while IFS= read -r path; do
    [[ -n $path ]] || continue
    [[ $(git ls-files -s -- "$path" | awk '{print $1}') == 160000 ]] && continue
    size=$(git cat-file -s ":$path" 2>/dev/null || echo 0)
    if [[ $size -gt $LARGE_FILE_LIMIT ]]; then
      fail "$path is $size bytes, over the $LARGE_FILE_LIMIT byte limit. Keep build output and binaries out of git."
    fi
  done < <(git diff --cached --name-only --diff-filter=AM)
}

pre_commit() {
  check_branch
  if [[ -f tools/hooks/pins.sh ]]; then
    bash tools/hooks/pins.sh
  fi
  check_large_files
}

secrets() {
  if ! command -v gitleaks >/dev/null 2>&1; then
    echo "! gitleaks is not installed; secret scan skipped." >&2
    return 0
  fi
  if gitleaks git --help >/dev/null 2>&1; then
    gitleaks git --pre-commit --staged --redact --no-banner --log-level warn
  else
    gitleaks protect --staged --redact --no-banner --log-level warn
  fi
}

commit_msg() {
  local file=$1 subject branch types re
  [[ $file == /* ]] || file=$start_dir/$file
  subject=$(grep -v '^#' "$file" | sed -n '/[^[:space:]]/{p;q;}' || true)
  branch=$(current_branch)
  [[ -n $subject ]] || fail "Empty commit message."

  case $subject in
    "Merge "* | "Revert \""*) return 0 ;;
  esac
  [[ ${#subject} -le 100 ]] || fail "Subject is ${#subject} characters; keep it within 100."

  if is_wip "$subject"; then
    if is_protected "$branch" || is_integration "$branch"; then
      fail "'${subject%%[: !]*}' commits belong on feature branches only."
    fi
    return 0
  fi

  types="feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert"
  re='^('"$types"')(\([a-zA-Z0-9._/-]+\))?!?: [^ ].*'
  [[ $subject =~ $re ]] && return 0
  fail "Use Conventional Commits: <type>(<scope>)?: <summary>
  types: ${types//|/, }
  example: fix(parser): accept empty input
  got: $subject"
}

check_work_file() {
  local head=$1 name file content found=0
  name=$(merged_branch_name)
  while IFS= read -r file; do
    case $file in
      docs/work/*/work.md) ;;
      *) continue ;;
    esac
    [[ -n $name ]] || { found=1; continue; }
    content=$(git show "$head:$file" 2>/dev/null || true)
    if grep -qxF -- "- Branch: $name" <<<"$content"; then
      found=1
    fi
  done < <(git diff --name-only "HEAD...$head")
  [[ $found == 1 ]] && return 0
  fail "Merging ${name:-this branch} into $INTEGRATION_BRANCH needs its work file updated on the branch:
  docs/work/<name>/work.md with the line '- Branch: ${name:-<branch>}' (just work new <name>)."
}

check_merge_into_integration() {
  local head subject name
  # Syncing the integration branch with its remote is not a feature merge.
  [[ ${GIT_REFLOG_ACTION:-} == pull* ]] && return 0
  name=$(merged_branch_name)
  [[ $name == "$INTEGRATION_BRANCH" ]] && return 0
  head=$(merge_head)
  while IFS= read -r subject; do
    if is_wip "$subject"; then
      fail "The branch still has '$subject'. Tidy it first:
  git rebase -i --autosquash <base>   (fold wip and fixups into real commits)"
    fi
  done < <(git log --format=%s "HEAD..$head")
  if [[ $REQUIRE_WORK_FILE == 1 ]]; then
    check_work_file "$head"
  fi
  run_check
}

pre_merge_commit() {
  local branch
  branch=$(current_branch)
  if is_protected "$branch"; then
    allowed && return 0
    fail "Do not merge into $branch here. Use a pull request (see AGENTS.md)."
  fi
  is_integration "$branch" || return 0
  check_merge_into_integration
}

is_zero() {
  [[ $1 =~ ^0+$ ]]
}

pre_push() {
  local local_sha remote_sha new need=0
  if [[ $RUN_CHECK_ON_PUSH != 1 ]]; then
    cat >/dev/null
    return 0
  fi
  while read -r _ local_sha _ remote_sha; do
    [[ -n ${local_sha:-} ]] || continue
    is_zero "$local_sha" && continue
    if is_zero "$remote_sha" || ! git cat-file -e "$remote_sha^{commit}" 2>/dev/null; then
      new=$(git rev-list -n 1 "$local_sha" --not --remotes)
    else
      new=$(git rev-list -n 1 "$remote_sha..$local_sha")
    fi
    [[ -n $new ]] && need=1
  done
  [[ $need == 1 ]] || return 0
  run_check
}

case ${1:-} in
  pre-commit) pre_commit ;;
  secrets) secrets ;;
  commit-msg) commit_msg "${2:?commit message file}" ;;
  pre-merge-commit) pre_merge_commit ;;
  pre-push) pre_push ;;
  *)
    echo "Usage: $0 pre-commit | secrets | commit-msg <file> | pre-merge-commit | pre-push" >&2
    exit 2
    ;;
esac
