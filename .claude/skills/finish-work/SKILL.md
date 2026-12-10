---
name: finish-work
description: Prepare finished work for the correct integration route without losing changes or bypassing approvals.
---

<!-- Managed by the component workflow sync. -->

# Finish work

1. Run `self-review`. Update Progress and Next and regenerate the work index.
2. Commit only this work; do not call it finished with work left uncommitted.
   Tidy temporary commits on your own feature branch before integration.
3. Push the feature branch. For Ask, prepare a PR to `develop` and wait for
   human review. For Show, obtain approval before merging into or pushing
   `next`. Keep the merge commit.
4. Do not create tags or release artifacts as part of ordinary work.
