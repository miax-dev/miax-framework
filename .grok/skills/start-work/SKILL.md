---
name: start-work
description: Start a scoped bug fix, feature or documentation change with the correct branch, planning tier and work record.
---

<!-- Managed by the component workflow sync. -->

# Start work

1. Read `AGENTS.md`, project context, the current focus, and active work records.
   Inspect the branch and working tree; do not switch away from unrelated local work.
2. Fetch `origin/next` and create the branch from it, named as in `AGENTS.md`,
   Branches, unless the maintainer assigned one or asked you to continue existing work.
3. Run `just work new <name> <tier>`; fill in the goal, issue link, and next step.
4. Plan by tier (`AGENTS.md`, Planning). For Tier 1, use `design-discussion`.
5. If multiple repositories are involved, use `cross-repo-change`.
