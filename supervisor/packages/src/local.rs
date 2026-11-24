//! Explicitly selected local builds. Checksums provide integrity, not publisher authentication.

use crate::catalog::{Artifact, Catalog};
use crate::error::{PackageError, Result};
use crate::trust::VerifiedCatalog;
use crate::util::{hex, is_sha256_hex, sha256_hex, write_atomic};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

pub const LOCAL_BUNDLE_FORMAT: &str = "miax-local-bundle/1";
pub const LOCAL_IMPORT_FORMAT: &str = "miax-local-import/1";
const MAX_MANIFEST_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BundleFile {
    pub path: String,
    pub sha256: String,
    pub size: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BundleManifest {
    pub format: String,
    pub catalog: Catalog,
    pub bootstrap: BundleFile,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manager: Option<BundleFile>,
}

#[derive(Clone, Debug)]
pub struct LocalBundle {
    pub directory: PathBuf,
    pub manifest: BundleManifest,
    pub sha256: String,
    bytes: Vec<u8>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ImportManifest {
    format: String,
    catalog: Catalog,
}

/// A separately selected package source, which need not be a bootstrap installer.
#[derive(Clone, Debug)]
pub struct LocalImport {
    pub directory: PathBuf,
    pub sha256: String,
    catalog: Catalog,
}

pub(crate) fn is_bundle_path(value: &str) -> bool {
    !value.is_empty()
        && !value.contains(['\\', ':', '\0'])
        && Path::new(value)
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
        && value != "bundle.json"
}

/// Reject symlinks at every level, including ones whose target is inside the bundle.
pub fn bundle_file(directory: &Path, relative: &str) -> Result<PathBuf> {
    if !is_bundle_path(relative) {
        return Err(PackageError::Verification(format!(
            "unsafe bundle path {relative:?}"
        )));
    }
    let mut path = directory.to_path_buf();
    for part in Path::new(relative).components() {
        path.push(part);
        let metadata =
            fs::symlink_metadata(&path).map_err(|error| PackageError::io(&path, error))?;
        if metadata.file_type().is_symlink() {
            return Err(PackageError::Verification(format!(
                "symlink in bundle path {relative:?}"
            )));
        }
    }
    if !path.is_file() {
        return Err(PackageError::Verification(format!(
            "bundle file {relative:?} is not a regular file"
        )));
    }
    Ok(path)
}

fn read_manifest(directory: &Path) -> Result<(PathBuf, Vec<u8>)> {
    let directory =
        fs::canonicalize(directory).map_err(|error| PackageError::io(directory, error))?;
    let path = directory.join("bundle.json");
    let metadata = fs::symlink_metadata(&path).map_err(|error| PackageError::io(&path, error))?;
    if !metadata.file_type().is_file() {
        return Err(PackageError::InvalidCatalog(
            "bundle.json must be a regular file, not a symlink".into(),
        ));
    }
    let file = File::open(&path).map_err(|error| PackageError::io(&path, error))?;
    let mut bytes = Vec::new();
    file.take(MAX_MANIFEST_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| PackageError::io(&path, error))?;
    if bytes.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(PackageError::InvalidCatalog(
            "local bundle manifest is too large".into(),
        ));
    }
    Ok((directory, bytes))
}

fn declared_files(
    catalog: &Catalog,
    extra: impl IntoIterator<Item = BundleFile>,
) -> Result<BTreeMap<String, BundleFile>> {
    let mut files = BTreeMap::new();
    let mut add = |file: BundleFile| -> Result<()> {
        if !is_sha256_hex(&file.sha256) || !is_bundle_path(&file.path) {
            return Err(PackageError::Verification(
                "invalid local bundle file".into(),
            ));
        }
        if let Some(previous) = files.insert(file.path.clone(), file.clone())
            && (previous.sha256 != file.sha256 || previous.size != file.size)
        {
            return Err(PackageError::Verification(
                "conflicting bundle file declarations".into(),
            ));
        }
        Ok(())
    };
    for file in extra {
        add(file)?;
    }
    for package in &catalog.packages {
        for version in &package.versions {
            for artifact in version.artifacts.values() {
                add(BundleFile {
                    path: artifact.url.clone(),
                    sha256: artifact.sha256.clone(),
                    size: artifact.size,
                })?;
            }
        }
    }
    Ok(files)
}

impl LocalBundle {
    pub fn open(directory: &Path) -> Result<Self> {
        let (directory, bytes) = read_manifest(directory)?;
        let manifest: BundleManifest = serde_json::from_slice(&bytes)
            .map_err(|error| PackageError::json("local bundle", error))?;
        if manifest.format != LOCAL_BUNDLE_FORMAT {
            return Err(PackageError::InvalidCatalog(
                "unsupported local bundle format".into(),
            ));
        }
        manifest.catalog.validate_local()?;
        let bundle = Self {
            directory,
            manifest,
            sha256: sha256_hex(&bytes),
            bytes,
        };
        bundle.files()?;
        Ok(bundle)
    }

    pub fn catalog(&self) -> VerifiedCatalog {
        VerifiedCatalog {
            catalog: self.manifest.catalog.clone(),
            key_id: "local-build".into(),
            sha256: self.sha256.clone(),
        }
    }

    fn files(&self) -> Result<BTreeMap<String, BundleFile>> {
        declared_files(
            &self.manifest.catalog,
            std::iter::once(self.manifest.bootstrap.clone()).chain(self.manifest.manager.clone()),
        )
    }

    /// Copy only manifest-declared files into a new owned snapshot, checking bytes while copying.
    /// A caller publishes the completed directory; a failed copy is never a selected source.
    pub fn snapshot(&self, destination: &Path, max_artifact_bytes: u64) -> Result<Self> {
        fs::create_dir(destination).map_err(|error| PackageError::io(destination, error))?;
        for file in self.files()?.values() {
            copy_file(
                &self.directory,
                file,
                &destination.join(&file.path),
                max_artifact_bytes,
                &|_, _| {},
                &|| false,
            )?;
        }
        write_atomic(&destination.join("bundle.json"), &self.bytes)?;
        Self::open(destination)
    }
}

impl LocalImport {
    /// Accept import-only manifests as well as existing complete local bundles.
    pub fn open(directory: &Path) -> Result<Self> {
        #[derive(Deserialize)]
        struct Format {
            format: String,
        }
        let (directory, bytes) = read_manifest(directory)?;
        let format: Format = serde_json::from_slice(&bytes)
            .map_err(|error| PackageError::json("local import", error))?;
        let catalog = match format.format.as_str() {
            LOCAL_IMPORT_FORMAT => {
                let manifest: ImportManifest = serde_json::from_slice(&bytes)
                    .map_err(|error| PackageError::json("local import", error))?;
                manifest.catalog.validate_local()?;
                declared_files(&manifest.catalog, std::iter::empty())?;
                manifest.catalog
            }
            LOCAL_BUNDLE_FORMAT => {
                let manifest: BundleManifest = serde_json::from_slice(&bytes)
                    .map_err(|error| PackageError::json("local bundle", error))?;
                manifest.catalog.validate_local()?;
                declared_files(
                    &manifest.catalog,
                    std::iter::once(manifest.bootstrap).chain(manifest.manager),
                )?;
                manifest.catalog
            }
            _ => {
                return Err(PackageError::InvalidCatalog(
                    "unsupported local import format".into(),
                ));
            }
        };
        Ok(Self {
            directory,
            sha256: sha256_hex(&bytes),
            catalog,
        })
    }

    pub fn catalog(&self) -> VerifiedCatalog {
        VerifiedCatalog {
            catalog: self.catalog.clone(),
            key_id: "local-build".into(),
            sha256: self.sha256.clone(),
        }
    }
}

pub fn copy_artifact(
    directory: &Path,
    artifact: &Artifact,
    destination: &Path,
    limit: u64,
    progress: &(dyn Fn(u64, u64) + Send + Sync),
) -> Result<()> {
    copy_artifact_cancellable(directory, artifact, destination, limit, progress, &|| false)
}

pub fn copy_artifact_cancellable(
    directory: &Path,
    artifact: &Artifact,
    destination: &Path,
    limit: u64,
    progress: &(dyn Fn(u64, u64) + Send + Sync),
    cancelled: &(dyn Fn() -> bool + Send + Sync),
) -> Result<()> {
    copy_file(
        directory,
        &BundleFile {
            path: artifact.url.clone(),
            sha256: artifact.sha256.clone(),
            size: artifact.size,
        },
        destination,
        limit,
        progress,
        cancelled,
    )
}

fn copy_file(
    directory: &Path,
    file: &BundleFile,
    destination: &Path,
    limit: u64,
    progress: &(dyn Fn(u64, u64) + Send + Sync),
    cancelled: &(dyn Fn() -> bool + Send + Sync),
) -> Result<()> {
    if cancelled() {
        return Err(PackageError::Cancelled);
    }
    if file.size > limit {
        return Err(PackageError::Verification(format!(
            "{} exceeds the local import size limit",
            file.path
        )));
    }
    let source = bundle_file(directory, &file.path)?;
    let mut input = File::open(&source).map_err(|error| PackageError::io(&source, error))?;
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent).map_err(|error| PackageError::io(parent, error))?;
    }
    let mut output =
        File::create(destination).map_err(|error| PackageError::io(destination, error))?;
    let mut hasher = Sha256::new();
    let mut received = 0;
    let mut buffer = [0; 128 * 1024];
    progress(0, file.size);
    loop {
        if cancelled() {
            return Err(PackageError::Cancelled);
        }
        let count = input
            .read(&mut buffer)
            .map_err(|error| PackageError::io(&source, error))?;
        if count == 0 {
            break;
        }
        received += count as u64;
        if received > file.size {
            return Err(PackageError::Verification(format!(
                "{} exceeds its declared size",
                file.path
            )));
        }
        hasher.update(&buffer[..count]);
        output
            .write_all(&buffer[..count])
            .map_err(|error| PackageError::io(destination, error))?;
        progress(received, file.size);
    }
    if received != file.size || hex(&hasher.finalize()) != file.sha256 {
        return Err(PackageError::Verification(format!(
            "local bundle size/checksum mismatch: {}",
            file.path
        )));
    }
    output
        .sync_all()
        .map_err(|error| PackageError::io(destination, error))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DownloadLimits, NoActivationGuard, PackageManager, PackageManagerOptions, ResolveRequest,
        TrustedKeys, resolve,
    };
    use semver::Version;
    use serde_json::json;
    use std::os::unix::fs::symlink;
    use std::sync::atomic::{AtomicBool, Ordering};
    use uuid::Uuid;

    struct Workspace(PathBuf);
    impl Workspace {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("miax-local-bundle-{}", Uuid::new_v4()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
        fn build(&self, name: &str, body: &[u8], version: &str) -> PathBuf {
            let directory = self.0.join(name);
            fs::create_dir_all(directory.join("packages")).unwrap();
            fs::write(directory.join("packages/payload"), body).unwrap();
            let checksum = sha256_hex(body);
            let manifest = json!({
                "format": LOCAL_BUNDLE_FORMAT,
                "bootstrap": {"path":"packages/payload", "sha256":checksum, "size":body.len()},
                "catalog": {
                    "schema_version":1, "generated_at":"2026-01-01T00:00:00Z",
                    "sequence":1, "channels":{"stable":{}},
                    "packages":[{
                        "id":"resource", "name":"Resource", "kind":"resource", "selection":"mandatory",
                        "versions":[{"version":version, "channels":["stable"], "artifacts":{
                            "macos-arm64":{"url":"packages/payload", "sha256":checksum,
                                "size":body.len(), "format":"file", "entry":"payload"}
                        }}]
                    }]
                }
            });
            fs::write(
                directory.join("bundle.json"),
                serde_json::to_vec(&manifest).unwrap(),
            )
            .unwrap();
            directory
        }
        fn import(&self, name: &str, body: &[u8], version: &str) -> PathBuf {
            let directory = self.build(name, body, version);
            let path = directory.join("bundle.json");
            let mut manifest: serde_json::Value =
                serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            manifest["format"] = json!(LOCAL_IMPORT_FORMAT);
            manifest.as_object_mut().unwrap().remove("bootstrap");
            manifest["catalog"]["packages"][0]["id"] = json!("speech-upstream-example");
            manifest["catalog"]["packages"][0]["selection"] = json!("optional");
            fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
            directory
        }
    }
    impl Drop for Workspace {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn moved_bundle_import_survives_source_removal_and_remote_parser_stays_strict() {
        let workspace = Workspace::new();
        let original = workspace.build("checkout", b"first", "0.1.0+local.first");
        let moved = workspace.0.join("elsewhere");
        fs::rename(original, &moved).unwrap();
        let bundle = LocalBundle::open(&moved).unwrap();
        assert!(Catalog::parse(&serde_json::to_vec(&bundle.manifest.catalog).unwrap()).is_err());
        let imported = bundle.snapshot(&workspace.0.join("owned"), 1024).unwrap();
        fs::remove_dir_all(moved).unwrap();
        let artifact = &imported.manifest.catalog.packages[0].versions[0].artifacts["macos-arm64"];
        let output = workspace.0.join("copied");
        copy_artifact(&imported.directory, artifact, &output, 1024, &|_, _| {}).unwrap();
        assert_eq!(fs::read(output).unwrap(), b"first");
    }

    #[test]
    fn rejects_traversal_symlinks_missing_files_and_corrupt_bytes() {
        let workspace = Workspace::new();
        let directory = workspace.build("build", b"valid", "0.1.0+local.first");
        for path in [
            "../outside",
            "/absolute",
            "C:/file",
            "packages\\file",
            "packages/../file",
            "https://example.test/a",
        ] {
            assert!(bundle_file(&directory, path).is_err(), "{path}");
        }
        let bundle = LocalBundle::open(&directory).unwrap();
        fs::write(directory.join("packages/payload"), b"wrong").unwrap();
        assert!(bundle.snapshot(&workspace.0.join("corrupt"), 1024).is_err());
        fs::remove_file(directory.join("packages/payload")).unwrap();
        assert!(bundle.snapshot(&workspace.0.join("missing"), 1024).is_err());
        fs::write(directory.join("regular"), b"valid").unwrap();
        symlink("../regular", directory.join("packages/payload")).unwrap();
        assert!(bundle.snapshot(&workspace.0.join("symlink"), 1024).is_err());
    }

    #[test]
    fn local_import_copy_reports_progress_and_can_stop_before_completion() {
        let workspace = Workspace::new();
        let directory = workspace.import("large", &vec![7; 256 * 1024], "1.0.0");
        let bundle = LocalImport::open(&directory).unwrap();
        let catalog = bundle.catalog();
        let artifact = &catalog.catalog.packages[0].versions[0].artifacts["macos-arm64"];
        let stop = AtomicBool::new(false);
        let output = workspace.0.join("partial");
        let result = copy_artifact_cancellable(
            &directory,
            artifact,
            &output,
            1024 * 1024,
            &|received, _| {
                if received > 0 {
                    stop.store(true, Ordering::Relaxed);
                }
            },
            &|| stop.load(Ordering::Relaxed),
        );
        assert!(matches!(result, Err(PackageError::Cancelled)));
        assert!(fs::metadata(output).unwrap().len() < artifact.size);
    }

    #[test]
    fn import_only_sources_do_not_relax_primary_bundle_requirements() {
        let workspace = Workspace::new();
        let import = workspace.import("import", b"resource", "1.0.0");
        let primary = workspace.build("primary", b"bootstrap", "1.0.0");
        assert!(LocalImport::open(&import).is_ok());
        assert!(LocalBundle::open(&import).is_err());
        assert!(LocalImport::open(&primary).is_ok());

        let path = import.join("bundle.json");
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        manifest["catalog"]["packages"][0]["versions"][0]["artifacts"]["macos-arm64"]["url"] =
            json!("../outside");
        fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert!(LocalImport::open(&import).is_err());
    }

    #[tokio::test]
    async fn local_rebuilds_use_managed_activation_and_keep_a_real_rollback() {
        let workspace = Workspace::new();
        let first = workspace.build("first", b"old build", "0.1.0+local.first");
        let second = workspace.build("second", b"new build", "0.1.0+local.second");
        let selected = workspace.0.join("current");
        symlink(&first, &selected).unwrap();
        let manager = PackageManager::new(PackageManagerOptions {
            components_directory: workspace.0.join("components"),
            state_directory: workspace.0.join("state"),
            catalog_url: None,
            local_bundle_directory: Some(selected.clone()),
            channel: "stable".into(),
            trusted_keys: TrustedKeys::new(),
            supervisor_version: Version::new(0, 1, 0),
            target: "macos-arm64".into(),
            limits: DownloadLimits::default(),
            user_agent: "local-test".into(),
        })
        .unwrap();
        let plan = manager
            .plan_install(Vec::new(), false, Vec::new())
            .await
            .unwrap();
        manager
            .execute(&plan, &NoActivationGuard, &|_| {})
            .await
            .unwrap();
        fs::remove_file(&selected).unwrap();
        symlink(&second, &selected).unwrap();
        let plan = manager.check_updates().await.unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert!(matches!(
            plan.steps[0].action,
            crate::PlanAction::Update { .. }
        ));
        manager
            .execute(&plan, &NoActivationGuard, &|_| {})
            .await
            .unwrap();
        let current = manager
            .inventory()
            .unwrap()
            .packages
            .remove("resource")
            .unwrap();
        assert_eq!(
            fs::read(current.path.join("payload")).unwrap(),
            b"new build"
        );
        manager.rollback("resource").await.unwrap();
        let restored = manager
            .inventory()
            .unwrap()
            .packages
            .remove("resource")
            .unwrap();
        assert_eq!(
            fs::read(restored.path.join("payload")).unwrap(),
            b"old build"
        );
        fs::remove_file(selected).unwrap();
        assert!(manager.check_updates().await.is_err());
    }

    #[tokio::test]
    async fn explicit_import_verifies_source_and_supports_rollback() {
        let workspace = Workspace::new();
        let primary = workspace.build("primary", b"primary", "1.0.0");
        let first = workspace.import("first-import", b"one", "1.0.0");
        let second = workspace.import("second-import", b"two", "1.1.0");
        let manager = PackageManager::new(PackageManagerOptions {
            components_directory: workspace.0.join("components"),
            state_directory: workspace.0.join("state"),
            catalog_url: None,
            local_bundle_directory: Some(primary.clone()),
            channel: "stable".into(),
            trusted_keys: TrustedKeys::new(),
            supervisor_version: Version::new(0, 1, 0),
            target: "macos-arm64".into(),
            limits: DownloadLimits::default(),
            user_agent: "import-test".into(),
        })
        .unwrap();
        let id = "speech-upstream-example";
        assert!(
            manager
                .plan_install(vec![(id.into(), None)], false, Vec::new())
                .await
                .is_err()
        );

        let plan_for = |directory: &Path, version: &str| {
            let catalog = manager.local_import_catalog(directory).unwrap();
            resolve(
                &catalog.catalog,
                &manager.inventory().unwrap(),
                &ResolveRequest {
                    channel: "stable".into(),
                    requested: vec![(id.into(), Some(format!("={version}").parse().unwrap()))],
                    include_essential: false,
                    upgrade: false,
                    reinstall: Vec::new(),
                    supervisor_version: Version::new(0, 1, 0),
                    target: "macos-arm64".into(),
                },
            )
            .unwrap()
        };
        let first_plan = plan_for(&first, "1.0.0");
        let manifest_path = first.join("bundle.json");
        let original_manifest = fs::read(&manifest_path).unwrap();
        let selected_hash = LocalImport::open(&first).unwrap().sha256;
        let mut reformatted = original_manifest.clone();
        reformatted.push(b'\n');
        fs::write(&manifest_path, reformatted).unwrap();
        assert!(
            manager
                .execute_cancellable_from_local_import_checked(
                    &first,
                    &selected_hash,
                    &first_plan,
                    &NoActivationGuard,
                    &|_| {},
                    &|| false
                )
                .await
                .is_err()
        );
        assert!(manager.inventory().unwrap().packages.is_empty());
        fs::write(&manifest_path, &original_manifest).unwrap();
        let mut changed: serde_json::Value = serde_json::from_slice(&original_manifest).unwrap();
        changed["catalog"]["packages"][0]["kind"] = json!("plugin");
        fs::write(&manifest_path, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(
            manager
                .execute_cancellable_from_local_import(
                    &first,
                    &first_plan,
                    &NoActivationGuard,
                    &|_| {},
                    &|| false
                )
                .await
                .is_err()
        );
        assert!(manager.inventory().unwrap().packages.is_empty());

        fs::write(&manifest_path, original_manifest).unwrap();
        fs::write(first.join("packages/payload"), b"bad").unwrap();
        assert!(
            manager
                .execute_cancellable_from_local_import(
                    &first,
                    &first_plan,
                    &NoActivationGuard,
                    &|_| {},
                    &|| false
                )
                .await
                .is_err()
        );
        assert!(manager.inventory().unwrap().packages.is_empty());
        fs::write(first.join("packages/payload"), b"one").unwrap();
        manager
            .execute_cancellable_from_local_import(
                &first,
                &first_plan,
                &NoActivationGuard,
                &|_| {},
                &|| false,
            )
            .await
            .unwrap();

        let second_plan = plan_for(&second, "1.1.0");
        manager
            .execute_cancellable_from_local_import(
                &second,
                &second_plan,
                &NoActivationGuard,
                &|_| {},
                &|| false,
            )
            .await
            .unwrap();
        let installed = manager.inventory().unwrap().packages.remove(id).unwrap();
        assert_eq!(fs::read(installed.path.join("payload")).unwrap(), b"two");
        manager.rollback(id).await.unwrap();
        let restored = manager.inventory().unwrap().packages.remove(id).unwrap();
        assert_eq!(fs::read(restored.path.join("payload")).unwrap(), b"one");
        assert_eq!(
            manager.options().local_bundle_directory.as_ref(),
            Some(&primary)
        );
    }
}
