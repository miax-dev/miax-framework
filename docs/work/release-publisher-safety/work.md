# release-publisher-safety

- Tier: 0
- Branch: feature/release-publisher-safety
- Issue: pending
- Repos: miax-framework, roscoe-services, roscoe-development

## Goal

Allow product builds of the reusable supervisor to report the consuming
product's version, while standalone Framework builds retain the crate version.

## Decisions

- The owner approved the Services product version for product builds.

## Progress

- Added the build-time `ROSCOE_SUPERVISOR_VERSION` override with the Framework
  crate version as the default.
- Updated the supervisor docs and control-protocol field description.
- Framework `just check` passed; Python tests were skipped because this
  checkout has no virtual environment.
- Running the binary with the `0.1.1` override reported that version.

## Next

Integrate the Framework provider change into `next` before merging the
Services consumer change.
