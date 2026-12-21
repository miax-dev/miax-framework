# Package catalog and installation

Status: initial contract for the optional MIAX supervisor's package mechanism,
implemented by the Rust crate `miax-supervisor-packages` in
`supervisor/packages`. It is application-neutral: the application supplies the
trusted signing keys, catalog URL, update channel, directories and catalog
contents. New component releases only need new catalog entries; the
supervisor code does not change.

The machine-readable catalog-body contract is
[package-catalog-v1](contracts/package-catalog-v1.md), including the schema
and shared fixtures. The existing `schema_version: 1` is unchanged.

## Explicit local builds

`[packages].local_bundle_directory` selects `bundle.json` in an
application-provisioned directory instead of `catalog_url`; configuring both
is an error. Local mode needs no signing key and never contacts the network.
Missing or damaged local files are errors, not a reason to use the remote
catalog or cache.

The `miax-local-bundle/1` JSON object contains `format`, a `catalog` object
using the body schema below, a `bootstrap` file declaration and an optional
`manager` file declaration. File declarations contain `path`, `sha256` and
`size`. Artifact `url` fields in this mode are relative bundle paths, not URLs.
Absolute paths, traversal, backslashes, schemes and symlinked artifact paths
are rejected. `LocalBundle::snapshot` copies only declared files and verifies
their exact sizes/hashes while copying. The ordinary remote `Catalog::parse`
continues requiring HTTPS.

Local selection represents explicit trust in local code; checksums do not
authenticate its publisher. The consuming application owns consent, import
permissions and atomic publication of a completed service-readable snapshot.
The package manager still resolves dependencies and uses the existing
journaled staging, guarded activation and rollback pipeline. Local catalog
sequence identifies a build; remote publication rollback/signature rules do
not apply to explicit local selection.

### Separately selected local imports

An application may configure additional local bundle directories under
`[packages.local_import_sources.<name>]` with an absolute `directory` and a
reserved `package_prefix` ending in `-`. Prefixes must not overlap, and the
configured primary catalog must not use a reserved prefix. An import catalog
may contain only optional packages in its own namespace, each with exactly one
selected version; it cannot contain a runtime or supervisor package.

`install_local_import` selects one named source and supplies the SHA-256 of
its exact `bundle.json`. The supervisor rejects an unknown source, a missing
package, a changed manifest (including between planning and execution), or a
conflicting primary namespace; it never falls back to the primary source. An
import can use `miax-local-import/1`,
containing only `format` and `catalog`; it is not a standalone installer and
does not declare a bootstrap. Existing `miax-local-bundle/1` imports remain
supported. A primary local build still requires its bootstrap and cannot use
the import-only format. The application is responsible for making the directory
service-readable, verifying any upstream downloads, obtaining consent, and
publishing a complete bundle. A local checksum is not publisher authentication.
Import sources are not fetched by the supervisor and do not alter its primary
source or automatic update checks.

Imported packages use the same inventory, journal, extraction limits,
activation and rollback as other packages. `list_packages` shows installed
imports; discovering or updating an import requires another explicit
application-selected bundle. Every execution checks that the catalog's full
contents still match the plan, even if its sequence number did not change.
Selected packages and dependencies are reinstalled when the selected artifact
or installed metadata differs, even if the package version is unchanged.

Use distinct semantic-version build metadata, e.g. `0.1.0+local.<digest>`, for
rebuilds of the same product version. They retain separate package directories
and previous-build rollback. The supervisor reports its installed local build
identity from its canonical version directory; the launcher and durable
operation receipts check that identity, not merely the base product version.

## Signed envelope

The catalog URL serves a JSON envelope:

```json
{
  "format": "miax-signed-catalog/1",
  "key_id": "3f1c0a9e5b7d2c44",
  "signature": "<base64 Ed25519 signature>",
  "catalog": "<catalog JSON text>"
}
```

- `catalog` holds the exact catalog JSON text as a string. Clients verify the
  signature over those bytes and then parse them, so no JSON canonicalisation is
  needed.
- `signature` is standard padded base64 of the 64-byte Ed25519 signature over
  `"miax-package-catalog-v1\n"` followed by the UTF-8 bytes of `catalog`. The
  prefix separates catalog signatures from any other use of the key.
- `key_id` selects one of the application's trusted public keys. Several keys
  may be trusted at once so keys can be rotated: publish with the new key once
  every supported supervisor build trusts it, then drop the old key.

Trusted public keys are compiled into the application's supervisor build
(`TrustedKeys::from_base64_pairs`). A public key is the standard base64 of its
32 raw bytes. Secret keys never enter a repository.

## Catalog body

```json
{
  "schema_version": 1,
  "generated_at": "2026-11-09T12:00:00Z",
  "sequence": 42,
  "expires_at": "2026-12-09T12:00:00Z",
  "channels": {
    "stable": {"description": "Released versions"},
    "beta": {}
  },
  "packages": [
    {
      "id": "runtime",
      "name": "Runtime",
      "description": "Assistant runtime",
      "kind": "runtime",
      "selection": "mandatory",
      "versions": [
        {
          "version": "1.2.0",
          "channels": ["stable", "beta"],
          "min_supervisor_version": "0.1.0",
          "released_at": "2026-11-08T10:00:00Z",
          "notes": "Optional release notes",
          "dependencies": [{"id": "speech-models", "version": "^1.0"}],
          "artifacts": {
            "macos-arm64": {
              "url": "https://downloads.example.com/runtime-1.2.0-macos-arm64.tar.gz",
              "sha256": "<64 lowercase hex digits>",
              "size": 123456789,
              "format": "tar.gz",
              "entry": "runtime/runtime-binary",
              "unpacked_size": 400000000
            }
          },
          "contents": [
            {"kind": "runtime", "name": "runtime", "path": "runtime/runtime-binary"},
            {"kind": "module", "name": "conversation", "path": "runtime/_internal"},
            {"kind": "model", "name": "whisper-base", "path": "models/whisper-base"}
          ]
        }
      ]
    }
  ]
}
```

Rules enforced when parsing (`Catalog::parse`):

- `schema_version` is `1`. Unknown fields are rejected so mistakes surface
  when signing.
- `generated_at` is RFC 3339. `expires_at` is optional; when present it must
  be later, and clients refuse it after that date. Deployments using live
  publication checks need not expire unchanged catalogs.
- `sequence` increases with every publication. Clients persist the last
  accepted sequence and the SHA-256 of its text, reject lower sequences
  (rollback protection) and reject a different catalog with an equal sequence.
- Identifiers (package ids, channel names, targets) use lowercase ASCII
  letters, digits, `.`, `_` and `-`, at most 64 characters.
- `kind` is `runtime`, `module`, `plugin`, `model`, `resource` or `supervisor`.
  A package may combine any of these in `contents`, whose `kind` is `runtime`,
  `module`, `plugin`, `model`, `resource` or `executable`.
- `selection` is application policy: `mandatory` packages are always installed
  and cannot be removed; `essential` ones are installed by default and may be
  removed; `optional` ones are installed on request.
- Versions are semantic versions and unique per package. Every version lists the
  channels offering it; each channel must be declared in `channels`.
- `dependencies` name other catalog packages with a semver requirement.
- `artifacts` are keyed by target `<os>-<arch>`, e.g. `macos-arm64`,
  `macos-x86_64`, `linux-x86_64`. `url` must be `https`. `sha256` and `size`
  describe the exact downloaded bytes. `format` is `tar.gz`, `zip` or `file`
  (a single file installed at `entry`). `entry` is the main executable or file
  relative to the package root; `unpacked_size` optionally lowers the
  extraction cap.
- Paths in `entry` and `contents` are relative and contain no `..`.

## Verification and download

1. For GitHub release-asset catalog URLs, query the live HTTPS release API
   with cache bypass and require an uploaded asset at that exact URL with a
   SHA-256 digest. Fetch the envelope with cache bypass, size cap and timeouts;
   require its complete bytes to match that publication digest. Only `https`
   redirects are followed. Network/API failure, missing publication digest,
   or a replacement race is an error, never a cached success.
2. Check the envelope format, the key ID, the signature, the catalog
   structure, expiry and sequence; then persist the accepted state.
3. Download each artifact over HTTPS with progress, rejecting artifacts larger
   than the configured cap or the declared size, and verify the exact size and
   SHA-256 before anything is unpacked.

Planning always refreshes online; cached metadata is for inspection only.
This detects a stale download CDN response and rollback relative to remembered
state without forcing periodic re-signing. It trusts GitHub's HTTPS API for
current publication and does not protect against a compromised publisher
account or TLS authority. Non-GitHub HTTPS catalogs retain generic download
verification; deployments using those must choose their own freshness policy
(for example explicit expiry). Installed runtimes do not require connectivity.

## Installation layout

```text
<components>/<id>/<version>/       unpacked package and .miax-manifest.json
<components>/<id>/current          relative symlink to <version>
<components>/.staging/<operation>/ artifact, root/ (unpacking) and replaced/
<state>/inventory.json             installed packages
<state>/journal.jsonl              operation journal
<state>/catalog-state.json         last accepted sequence and digest
<state>/catalog.json               last accepted signed catalog
```

`<state>` is the directory the application passes as the package state
directory, for example `<supervisor state>/packages`. Durable application data
stays outside the components directory.

Installing one package version:

1. **Begin** – journal the operation and create its staging directory.
2. Download and verify the artifact into the staging directory.
3. Unpack into `root/`. Extraction rejects absolute paths, `..` components,
   writes through earlier symlinks, symlinks whose target is absolute or
   resolves outside the package, hard links and special files; it drops set-id
   bits and caps the unpacked bytes. The entry and every `contents` path must
   exist; runtime and supervisor entries must be executable. A manifest with the
   size and SHA-256 of every file is written to `.miax-manifest.json`.
4. **Staged** – journal, then rename `root/` to `<id>/<version>` (an existing
   directory for that version is first moved to `replaced/`).
5. **Activated** – create a temporary symlink and rename it over `current`,
   then journal. The application may stop the component before and check its
   health after this step (`ActivationGuard`); a failed check rolls back.
6. **Committed** – update the inventory, journal, remove staging data and
   prune versions other than the current and previous one.

The previous version stays on disk; `rollback(id)` switches `current` back to
it only if its saved manifest matches the package/target, its dependencies are
installed at compatible versions, and all installed dependents accept the
restored version. Refusal returns a dependency conflict before journal or
inventory changes; the supervisor also preflights before stopping a runtime.
This uses local installed metadata and works without fetching the catalog.
Rollback never silently downgrades other packages. Transaction recovery/undo
still restores recorded state independently of these user-request checks.
`remove(id)` removes `current`, the inventory entry and the package
directory; it refuses mandatory packages and packages other installed packages
depend on.

### Recovery

The journal holds one JSON object per line with the operation ID, kind
(`install`, `rollback`, `remove`), package, phase (`begin`, `staged`,
`activated`, `committed`, `rolled_back`), the from/to versions and the staging
directory. At start the supervisor calls `recover_interrupted()`:

- uncommitted installs are rolled back: a placed version directory is removed,
  a replaced directory is restored and `current` points to the previous version
  again (or is removed for a first install);
- rollbacks and removals that already switched `current` are completed;
- leftover staging directories are removed and the journal is compacted once no
  operation is pending.

### Inventory and detection

`inventory.json` records for each package its id, name, kind, version,
previous version, version directory, `installed_at`, selection, target, entry,
minimum supervisor version, dependencies and contents.

`detect` classifies every package in the inventory or catalog:

- `absent` – not installed;
- `installed` – intact and usable;
- `incompatible` – intact but built for another target, requiring a newer
  supervisor, or with unmet dependencies;
- `damaged` – `current` missing or wrong, manifest missing, files missing or
  changed (sizes, link targets, entry permissions; `Full` depth also checks
  SHA-256).

## Planning

`resolve` selects the requested packages, all mandatory packages and optionally
the essential ones, plus their dependencies on the configured channel. It picks
the newest version that satisfies every requirement (including those of
installed packages outside the request), supports the running supervisor and has
an artifact for the target; without `upgrade` it keeps installed versions that
still satisfy every requirement. The plan lists ordered `install`, `update`,
`downgrade` and `reinstall` steps (dependencies first), the unchanged packages
and the total download size. `check_updates` plans upgrades of every installed
package plus missing mandatory ones. `PackageManager::execute` runs a plan step
by step and reports progress events (`plan_started`, `step_started`,
`downloading`, `unpacking`, `activating`, `committed`, `rolled_back`,
`plan_finished`).

Supervisor packages are installed like any other package; `miax-launcher`
then switches the running supervisor to the new version
(see [launcher and self-update](supervisor.md#launcher-and-self-update)).

## Configuration

The application can embed the optional `[packages]` section in its supervisor
configuration (`PackagesConfig`):

```toml
[packages]
catalog_url = "https://downloads.example.com/catalog.json"
components_directory = "/path/to/components"
channel = "stable"              # optional; the application decides
max_download_bytes = 8589934592 # optional
max_unpacked_bytes = 34359738368
download_timeout_secs = 14400
trusted_keys = [{ key_id = "release-2026", public_key = "<base64 Ed25519>" }]
runtime_package = "example-runtime" # optional
check_interval_hours = 24           # optional; off by default

[packages.local_import_sources.speech]
directory = "/path/to/speech-import"
package_prefix = "speech-upstream-"
```

`trusted_keys` lists the catalog signing keys the installation trusts (key ID
and standard base64 of the 32-byte Ed25519 public key); the application ships
them, and at least one is required. `runtime_package` names the package that
provides the supervisor's runtime command: activating or rolling it back stops
the runtime and requires it to become ready again. `check_interval_hours`
enables a background check that only records available updates. The
supervisor keeps package state in `<state directory>/packages`. The package
commands are described in the
[control protocol](supervisor-protocol.md#packages).

Archive entries may sit at the archive's top level: a runtime packaged as
`example-runtime` plus `_internal/` uses `entry = "example-runtime"`, and the
installer marks the entry executable.

## Signing tool

`miax-catalog` (built from `supervisor/packages`):

```sh
miax-catalog keygen --out-dir ~/keys --name release [--key-id ID]
miax-catalog sign catalog.json --key ~/keys/release.secret.json --out catalog.signed.json
miax-catalog verify catalog.signed.json --public-key ~/keys/release.public.json
miax-catalog fetch https://github.com/owner/repo/releases/download/catalog/catalog.json \
  --public-key ~/keys/release.public.json --out catalog.signed.json
```

`keygen` writes `<name>.secret.json` (mode 0600) and `<name>.public.json`, each
`{"algorithm": "ed25519", "key_id": …, "public_key": …}` with `secret_key` in
the secret file only. The default key ID is the first 16 hex digits of the
public key's SHA-256. `sign` validates the catalog before signing. Keep secret
keys out of repositories.
`verify` checks a local document, not whether it is currently published.
`fetch` also applies the online publication check. `--allow-expired` allows a
publisher to extend a legacy expired catalog while retaining signature checks;
normal clients do not use it.
