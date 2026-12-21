---
name: finish-work
description: Prepare finished work for the correct integration route without losing changes or bypassing approvals.
---

<!-- Managed by the component workflow sync. -->

# Finish work

1. Run `self-review`. Update Progress and Next and regenerate the work index.
2. Commit only this work; do not call it finished with work left uncommitted.
   Tidy temporary commits on your own feature branch (`AGENTS.md`, Commits).
3. Push the feature branch and merge it into `next` as `AGENTS.md`, Branches
   says. Ask work goes the same way; its classification is already in the
   work file (`AGENTS.md`, Show and Ask).
4. Do not create tags or release artifacts as part of ordinary work.
