---
name: start-work
description: Start a scoped bug fix, feature or documentation change with the correct branch, planning tier and work record.
---

<!-- Managed by the component workflow sync. -->

# Start work

1. Read `AGENTS.md`, project context, the current focus, and active work records.
   Inspect the branch and working tree; do not switch away from unrelated local work.
2. Fetch `origin/develop`. Use `feature/<name>` from it unless the maintainer
   assigned a branch or asked you to continue existing work.
3. Run `just work new <name> <tier>`; fill in the goal, issue link, and next step.
   Leave `Issue: pending` if an issue cannot be linked.
4. A small fix needs a clear goal. For a feature, architecture or library
   choice, agree the design before implementing. Use `design-discussion`.
5. If multiple repositories are involved, use `cross-repo-change`.
