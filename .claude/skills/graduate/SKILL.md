---
name: graduate
description: Prepare human review of a batch of finished changes from next into develop without merging or releasing it.
---

<!-- Managed by the component workflow sync. -->

# Graduate next

1. Fetch updated refs. Compare `origin/develop...origin/next` and group work by
   merge and work record. Flag unreviewable changes and excluded features.
2. Draft a digest: what changed, what a reviewer will notice, how to try it,
   risks, and missing evidence. Include commits, issues, ADRs, and checks.
3. For coordinated work, validate the checked-out combination. Do not commit
   unrelated submodule movement. Excluded work needs an approved revert.
4. On request, open one `next` to `develop` PR per affected repo. The
   maintainer decides whether to merge; no release or tag is implied.
