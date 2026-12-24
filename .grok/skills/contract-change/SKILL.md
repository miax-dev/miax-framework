---
name: contract-change
description: Plan and validate a change to an API, IPC, CLI, schema or other cross-component contract.
---

<!-- Managed by the component workflow sync. -->

# Change a contract

1. Identify the provider, consumers, current version and source of truth.
2. Discuss the compatibility impact with the maintainer before changing the
   agreed interface. Update provider docs, schema and representative fixtures.
3. Verify that the provider produces and consumers parse the contract. Record
   the integration order and migration requirements.
4. A contract change is Ask work (`AGENTS.md`, Show and Ask); record it so.
