---
name: sync-agent-rules
description: Update generated agent guidance from its canonical workspace source instead of editing a copied block in a component.
---

<!-- Managed by the component workflow sync. -->

# Sync generated guidance

1. In the coordinating workspace, read the agent-rule sync documentation and
   inspect component checkouts. Create or use the approved feature branches.
2. Change canonical shared or product-specific sources there. Do not edit
   generated blocks, overwrite local instructions or mix audience scopes.
3. Run the workspace sync in check mode, then write mode, and check it again.
   Review and commit each destination independently without staging gitlinks.
