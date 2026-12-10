---
name: pull-from-next
description: Bring a published change from next into a dependent feature branch when required, without merging unrelated integration work.
---

<!-- Managed by the component workflow sync. -->

# Pull from next

1. Fetch refs; identify the exact feature or commit you need and why. Do not
   move a dirty checkout or merge the whole `next` branch by default.
2. If base changes or unrelated work would be included, discuss before
   integration. Prefer coordinating with the provider branch over duplicating commits.
3. Record the dependency in the work file and add `Requires: <repo> <branch>`
   to commits that need it. Re-run checks for the combined change.
