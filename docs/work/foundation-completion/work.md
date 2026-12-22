# foundation-completion

- Tier: 1
- Branch: feature/foundation-completion
- Issue: miax-dev/roscoe-development#12
- Repos: miax-framework, roscoe-core, roscoe-manager, roscoe-development

## Goal

Provide Roscoe-independent one-run approval, explicit managed Git ownership,
and tool-provider guidance for the approved foundation-completion design.

## Decisions

- Follow the approved workspace design. No memory redesign, new dependency,
  sandbox, release, or promotion to `develop`.
- Ownership is evidence of managed creation, not a branch prefix or folder
  suffix. Folder access alone grants no ownership.
- Persistent ownership records bind repository/ref/worktree identities and
  creation reflogs. First managed publication must create an absent remote ref;
  subsequent managed publication uses an exact commit lease.
- Approval authentication and durable module badges belong to the consumer.
  Framework grants are immutable, expiring, consume-once and process-local.
- Tool-provider guidance follows the offered tools, not product identity.

## Progress

- Implemented the approval ledger with focused expiration, replay and binding
  tests.
- Added managed worktree creation/publication and ownership persistence.
  Replaced prefix/suffix heuristics; corrected effective `git -C` resolution and
  conservative push destination/refspec handling.
- Protected ownership records from ordinary file/shell tools, including
  deletion of their containing directory.
- Added provider guidance and agent prompt integration, preserving guidance
  through scoped-provider merges. Fast/deep responder history retains request
  IDs needed for host-owned user-input evidence.
- All 229 framework Python tests pass using Core's existing environment with
  this worktree on `PYTHONPATH`. `just check` passes diagram and Rust checks;
  its Python selector reports the absent worktree-local virtual environment,
  so the explicit Python run above supplies that validation. All 37 diagrams
  have been regenerated and their check passes.

## Next

Publish this validated provider feature before updating the Core dependency
pin. Continue cross-component integration; the foundation remains incomplete
and must not be promoted to `develop`.
