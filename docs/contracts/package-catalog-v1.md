# MIAX package catalog v1

The supervisor package manager consumes the catalog body described in
[`package-catalog.md`](../package-catalog.md#catalog-body). The existing
`schema_version: 1` identifies this contract version. Its machine-readable
schema and shared fixtures live alongside this document; the `contents` array
is part of this catalog contract, not a separate manifest.

The schema covers JSON structure and rejects absolute or parent-traversal
content paths. Rust catalog validation remains authoritative for mode-specific
URL rules, path normalization, cross-references between channels and packages,
semantic-version parsing, expiry ordering, and other rules that require
context.

The package crate tests parse the shared fixtures, while the Framework Python
tests validate the fixtures against the JSON Schema. Core consumes the same
valid catalog fixture through its existing signed-catalog reader.
