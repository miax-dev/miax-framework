# Neutral folder trust defaults

- Tier: 1
- Branch: feature/neutral-folder-trust
- Issue: pending
- Repos: miax-framework

## Goal

Make the reusable folder-trust defaults and confirmation text consumer-neutral.

## Decisions

- Use `.agent-worktrees` and `agent/` as defaults.
- Keep `worktree_suffix` and `branch_prefix` as the existing override points.
- Consumers can retain their existing naming by setting both options explicitly.

## Progress

- Started from `origin/develop` after the user approved the implementation.
- Changed the generic defaults and confirmation text; Framework's focused
  `test_agent_tools.py` suite passes (7 tests).

## Next

Complete; the Framework change and its downstream adoption are merged.
