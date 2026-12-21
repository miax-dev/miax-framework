---
name: cross-repo-change
description: Coordinate one change across component repositories without silently advancing dependency or workspace pins.
---

<!-- Managed by the component workflow sync. -->

# Cross-repository work

1. Map provider and consumer responsibilities. Use matching feature names and
   link all branches from the work record; add a local merge note where required.
2. Keep source changes in their owning repository. Record sibling dependencies
   in commit bodies, and validate the provider and consumer together.
3. Do not stage the parent workspace's gitlinks as part of ordinary development.
   Commit a component dependency pin only when expected and tested.
4. Integrate providers before consumers (`AGENTS.md`, Commits and Branches).
