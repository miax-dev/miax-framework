---
name: board-sync
description: Reconcile work records, issues and pull requests with the configured project board without guessing their status.
---

<!-- Managed by the component workflow sync. -->

# Sync the board

1. Read the work record, linked issue, pull request and existing board item.
   Use the repository's configured project; don't guess a project by name.
2. Compare the demonstrated state with the board. A published feature branch
   is not necessarily reviewed, integrated, or released.
3. Update the existing item when authorized, avoiding duplicates. If the
   board is unavailable, keep the work record current and report the blocker.
