---
name: cleanup-branches
description: Inventory obsolete feature branches and prepare an exact cleanup list without deleting unpublished work.
---

<!-- Managed by the component workflow sync. -->

# Clean up branches

1. Fetch refs; check active worktrees, open pull requests and work records.
2. Verify each candidate's tip is reachable from the intended published
   integration branch. Do not assume that a closed PR means its branch is merged.
3. Exclude protected, active, divergent or unpushed branches. Present exact
   local and remote candidates and obtain approval before deletion.
