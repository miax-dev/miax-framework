# Neutral folder trust defaults

- Tier: 1
- Branch: feature/neutral-folder-trust
- Issue: pending
- Repos: miax-framework, core

## Goal

Make the reusable folder-trust defaults and confirmation text consumer-neutral.

## Decisions

- Use `.agent-worktrees` and `agent/` as defaults.
- Keep `worktree_suffix` and `branch_prefix` as the existing override points.
- Core integration is a separate consumer change and must explicitly retain
  Roscoe's current names.

## Progress

- Started from `origin/develop` after the user approved the implementation.
- Changed the generic defaults and confirmation text; Framework's focused
  `test_agent_tools.py` suite passes (7 tests).

## Next

Publish the Framework pull request and wait for its merge before Core updates
the Framework pin.
