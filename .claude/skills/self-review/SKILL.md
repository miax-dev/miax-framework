---
name: self-review
description: Review a feature branch before handoff or integration, classify it as Show or Ask, and report concrete remaining risk.
---

<!-- Managed by the component workflow sync. -->

# Self-review

1. Compare the feature with its intended base and read the complete net diff.
   Separate unrelated working-tree changes from your own.
2. Look for incorrect behavior, regressions, missing failure handling, platform
   assumptions, and stale docs or contracts. Run `just check`; report skipped tests.
3. Classify as Ask if the change touches a contract, an accepted decision,
   release or signing, security, user data deletion or migration, or adds a
   third-party dependency. When in doubt, choose Ask. Otherwise it is Show.
4. Record the classification, evidence and unresolved risks in the work file.
