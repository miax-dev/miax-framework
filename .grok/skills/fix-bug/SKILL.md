---
name: fix-bug
description: Diagnose and repair a defect with a focused regression check, escalating when the fix would change an agreed contract or design.
---

<!-- Managed by the component workflow sync. -->

# Fix a bug

1. Use `start-work` if this is a new unit. Identify the observed and expected
   behavior and the smallest safe test that distinguishes them.
2. Locate the root cause. Fix it without unrelated cleanup and add a regression
   case to the closest existing test suite where practical.
3. If the fix changes an established contract or accepted decision, use
   `contract-change` or `adr` before proceeding.
4. Verify the original symptom and run the relevant checks, then use `finish-work`.
