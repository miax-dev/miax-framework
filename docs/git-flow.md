# Git Flow workflow

This repository uses `master` and `develop`. The user's preference is normal
merge commits that preserve individual commits; squash merging is disabled on
GitHub. The workflow uses ordinary Git commands, not a required git-flow plugin.

## Branch roles

| Branch | Starts from | Purpose and completion |
| --- | --- | --- |
| `master` | existing bootstrap history | Release line; no routine development |
| `develop` | `master` initially | Integration line and GitHub default branch |
| `feature/<name>` | `develop` | Focused development; merge into `develop` |
| `release/<version>` | `develop` | Stabilize a planned release; merge into `master` and back into `develop` |
| `hotfix/<name>` | `master` | Fix a released version; merge into `master` and back into `develop` (or an active release branch) |

The initial implementation remains preserved as the bootstrap baseline on
`master`. Establishing these branches does not declare that code released, and
no release tag is created by this setup. Create release/hotfix branches only when
there is actual work for them; do not create empty placeholder branches.

## Feature work

Start with a clean working tree; inspect and preserve local changes first:

```sh
git fetch origin
git switch develop
git pull --ff-only
git switch -c feature/<name>
```

Make focused commits and run relevant checks. Push with an upstream when ready:

```sh
git push -u origin feature/<name>
```

Merge reviewed work into `develop` with a normal merge commit. With a pull
request, select **Create a merge commit**. For an authorized local integration:

```sh
git switch develop
git pull --ff-only
git merge --no-ff feature/<name>
git push origin develop
```

`pull --ff-only` synchronizes the local branch without inventing integration
merges. `merge --no-ff` records the actual feature integration and preserves all
its commits. Do not use squash merges or rewrite shared history. Remove topic
branches only after confirming their commits are integrated and published.

## Releases and hotfixes

For an actual release task, create `release/<version>` from `develop`, perform
release fixes and version updates there, and validate the intended artifacts.
Finish by merging it with `--no-ff` into `master`, creating the approved annotated
`v<version>` tag on the release commit, and merging it back into `develop`.
Push branches and tag explicitly. Release numbering, artifacts, and publication
must be decided as part of that release, not inferred from the current package
version or the existence of `master`.

Start a released hotfix on `hotfix/<name>` from `master`. After validation,
merge it with `--no-ff` into `master`, apply the approved patch version/tag, and
bring the correction into `develop`. If release preparation is already active,
include the fix in that release branch so release completion brings it back into
`develop`. Check that all maintained lines receive the fix.

## Coordinating a consumer and the framework

Framework development does not automatically include consumer adoption
or validation. If a consumer uses this repository as a Git submodule, apply the
coordination steps below only when consumer integration is explicitly in scope.

1. For framework changes, fetch its remote and create a framework feature branch
   from its `origin/develop`; a freshly cloned submodule is normally detached.
2. Test, commit, and push framework work, then integrate it into framework
   `develop` with a normal merge commit.
3. On the corresponding consumer feature branch, select that published framework
   commit, run the application checks, and commit the updated submodule reference.
4. Follow the consumer's review and integration rules.

A consumer-only change need not modify the framework. For a consumer release,
pin an explicitly tested revision; prefer a released framework revision if
one applies.

Normal `git submodule update --init --recursive` restores the exact commit in
the consumer, regardless of the submodule's branch hint. Do not silently
advance the dependency using `--remote` during ordinary builds or setup. The
branch hint only selects the upstream for an explicitly requested remote update.
Do not update/reset through uncommitted framework work.

## GitHub and local defaults

This GitHub repository defaults to `develop`. Local working checkouts should be
on `develop` between tasks; start a feature branch before editing. `master` is
retained for releases; `main` has been renamed and is not a development branch.
GitHub allows merge commits and disallows squash merging. No branch-protection
rules, hooks, global Git settings, or release automation are installed by this
workflow setup.

Reference: [original Git Flow model](https://nvie.com/posts/a-successful-git-branching-model/).
