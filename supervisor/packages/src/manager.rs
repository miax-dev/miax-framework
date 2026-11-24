//! High-level asynchronous package operations for a supervisor.

use crate::download::{DownloadLimits, Downloader};
use crate::error::{PackageError, Result};
use crate::install::Installer;
use crate::inventory::{self, ComponentStatus, DetectionDepth, InstalledPackage, Inventory};
use crate::journal::{JournalPhase, OperationKind};
use crate::resolve::{self, Plan, PlanStep, ResolveRequest};
use crate::trust::{CatalogState, SignedCatalog, TrustedKeys, VerifiedCatalog};
use crate::util::{create_dir_all, write_atomic};
use semver::{Version, VersionReq};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use time::OffsetDateTime;
use uuid::Uuid;

/// `[packages]` section of an application's supervisor configuration.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PackagesConfig {
    #[serde(default)]
    pub catalog_url: Option<String>,
    /// Explicit local source; mutually exclusive with an online catalog.
    #[serde(default)]
    pub local_bundle_directory: Option<PathBuf>,
    /// Additional local sources, selected explicitly for an install.
    #[serde(default)]
    pub local_import_sources: BTreeMap<String, LocalImportSourceConfig>,
    pub components_directory: PathBuf,
    #[serde(default)]
    pub channel: Option<String>,
    #[serde(default)]
    pub max_download_bytes: Option<u64>,
    #[serde(default)]
    pub max_unpacked_bytes: Option<u64>,
    #[serde(default)]
    pub download_timeout_secs: Option<u64>,
    /// Catalog signing keys trusted by this installation. Applications may
    /// also add keys compiled into their build.
    #[serde(default)]
    pub trusted_keys: Vec<TrustedKeyConfig>,
    /// Package id of the runtime the supervisor runs. Activating or rolling
    /// back this package stops the runtime first and restarts it afterwards.
    #[serde(default)]
    pub runtime_package: Option<String>,
    /// Hours between background update checks; off when unset. Checks only
    /// record available updates and never install them.
    #[serde(default)]
    pub check_interval_hours: Option<u64>,
}

/// One trusted catalog signing key: `{ key_id = "...", public_key = "<base64>" }`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrustedKeyConfig {
    pub key_id: String,
    /// Standard base64 of the 32-byte Ed25519 public key.
    pub public_key: String,
}

/// An application-provisioned import source with its own reserved package namespace.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LocalImportSourceConfig {
    pub directory: PathBuf,
    pub package_prefix: String,
}

impl PackagesConfig {
    /// The configured trusted keys, validated.
    pub fn trusted_keys(&self) -> Result<TrustedKeys> {
        let mut keys = TrustedKeys::new();
        for key in &self.trusted_keys {
            keys.add_base64(&key.key_id, &key.public_key)?;
        }
        Ok(keys)
    }

    pub fn validate_local_import_sources(&self) -> Result<()> {
        let valid_id = |value: &str| {
            value
                .bytes()
                .next()
                .is_some_and(|first| first.is_ascii_lowercase() || first.is_ascii_digit())
                && value.bytes().all(|byte| {
                    byte.is_ascii_lowercase()
                        || byte.is_ascii_digit()
                        || matches!(byte, b'.' | b'_' | b'-')
                })
        };
        let mut prefixes: Vec<&str> = Vec::new();
        for (name, source) in &self.local_import_sources {
            if !valid_id(name) || name == "configured" {
                return Err(PackageError::Configuration(format!(
                    "invalid local import source name {name:?}"
                )));
            }
            if !source.directory.is_absolute()
                || !valid_id(&source.package_prefix)
                || !source.package_prefix.ends_with('-')
            {
                return Err(PackageError::Configuration(format!(
                    "local import source {name:?} needs an absolute directory and a package prefix ending in '-'"
                )));
            }
            if prefixes.iter().any(|prefix| {
                source.package_prefix.starts_with(*prefix)
                    || prefix.starts_with(source.package_prefix.as_str())
            }) {
                return Err(PackageError::Configuration(
                    "local import source package prefixes must not overlap".into(),
                ));
            }
            prefixes.push(source.package_prefix.as_str());
        }
        Ok(())
    }

    pub fn limits(&self) -> DownloadLimits {
        let mut limits = DownloadLimits::default();
        if let Some(bytes) = self.max_download_bytes {
            limits.max_artifact_bytes = bytes;
        }
        if let Some(bytes) = self.max_unpacked_bytes {
            limits.max_unpacked_bytes = bytes;
        }
        if let Some(seconds) = self.download_timeout_secs {
            limits.total_timeout = Duration::from_secs(seconds);
        }
        limits
    }
}

#[derive(Clone, Debug)]
pub struct PackageManagerOptions {
    pub components_directory: PathBuf,
    /// Package state directory, e.g. `<supervisor state>/packages`; holds
    /// `inventory.json`, `journal.jsonl`, `catalog-state.json` and the last
    /// verified `catalog.json`.
    pub state_directory: PathBuf,
    pub catalog_url: Option<String>,
    pub local_bundle_directory: Option<PathBuf>,
    pub channel: String,
    /// Catalog signing keys supplied by the application build.
    pub trusted_keys: TrustedKeys,
    pub supervisor_version: Version,
    /// Artifact target, normally [`crate::current_target`].
    pub target: String,
    pub limits: DownloadLimits,
    pub user_agent: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ProgressEvent {
    PlanStarted {
        steps: usize,
        download_bytes: u64,
    },
    StepStarted {
        index: usize,
        total: usize,
        id: String,
        version: Version,
    },
    Downloading {
        id: String,
        received: u64,
        total: u64,
    },
    Unpacking {
        id: String,
    },
    Activating {
        id: String,
    },
    Committed {
        id: String,
        version: Version,
    },
    RolledBack {
        id: String,
        reason: String,
    },
    PlanFinished,
}

/// Hooks around activation so the supervisor can stop a running component
/// before `current` switches and check its health afterwards. A failing
/// `after_activate` rolls the step back.
pub trait ActivationGuard: Send + Sync {
    fn before_activate(&self, step: &PlanStep) -> impl Future<Output = Result<()>> + Send;

    fn after_activate(&self, step: &PlanStep) -> impl Future<Output = Result<()>> + Send;

    /// Called after a step was rolled back following activation.
    fn rolled_back(&self, _step: &PlanStep) -> impl Future<Output = ()> + Send {
        async {}
    }
}

pub struct NoActivationGuard;

impl ActivationGuard for NoActivationGuard {
    async fn before_activate(&self, _step: &PlanStep) -> Result<()> {
        Ok(())
    }

    async fn after_activate(&self, _step: &PlanStep) -> Result<()> {
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct RecoveredOperation {
    pub operation_id: Uuid,
    pub kind: OperationKind,
    pub package: String,
    pub outcome: JournalPhase,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct RecoveryReport {
    pub operations: Vec<RecoveredOperation>,
}

pub struct PackageManager {
    options: PackageManagerOptions,
    installer: Installer,
    downloader: Downloader,
    catalog: Mutex<Option<Arc<VerifiedCatalog>>>,
    catalog_lock: tokio::sync::Mutex<()>,
    operation_lock: tokio::sync::Mutex<()>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trust::KeyFile;

    #[test]
    fn cached_catalog_does_not_authorize_an_offline_plan() {
        let key = ed25519_dalek::SigningKey::from_bytes(&[7; 32]);
        let public = KeyFile::public("test", &key.verifying_key())
            .public_key
            .unwrap();
        let keys = TrustedKeys::from_base64_pairs(&[("test", &public)]).unwrap();
        let directory = std::env::temp_dir().join(format!("miax-offline-test-{}", Uuid::new_v4()));
        let manager = PackageManager::new(PackageManagerOptions {
            components_directory: directory.join("components"),
            state_directory: directory.join("state"),
            catalog_url: None,
            local_bundle_directory: None,
            channel: "stable".into(),
            trusted_keys: keys,
            supervisor_version: Version::new(0, 1, 0),
            target: "macos-arm64".into(),
            limits: DownloadLimits::default(),
            user_agent: "test".into(),
        })
        .unwrap();
        let body = br#"{"schema_version":1,"generated_at":"2026-01-01T00:00:00Z","sequence":1,"channels":{"stable":{}},"packages":[]}"#;
        *manager.catalog.lock().unwrap() = Some(Arc::new(VerifiedCatalog {
            catalog: crate::Catalog::parse(body).unwrap(),
            key_id: "test".into(),
            sha256: crate::util::sha256_hex(body),
        }));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        assert!(runtime.block_on(manager.fresh_catalog()).is_err());
        assert!(manager.cached_catalog().unwrap().is_some());
        assert!(!directory.exists());
    }

    #[test]
    fn import_sources_require_absolute_paths_and_distinct_namespaces() {
        let mut config: PackagesConfig = serde_json::from_value(serde_json::json!({
            "components_directory": "/tmp/components",
            "local_import_sources": {
                "speech": {"directory": "/tmp/speech", "package_prefix": "speech-"},
                "other": {"directory": "/tmp/other", "package_prefix": "other-"}
            }
        }))
        .unwrap();
        config.validate_local_import_sources().unwrap();
        config
            .local_import_sources
            .get_mut("other")
            .unwrap()
            .package_prefix = "speech-more-".into();
        assert!(config.validate_local_import_sources().is_err());
        config
            .local_import_sources
            .get_mut("other")
            .unwrap()
            .package_prefix = "other-".into();
        config
            .local_import_sources
            .get_mut("other")
            .unwrap()
            .directory = "relative".into();
        assert!(config.validate_local_import_sources().is_err());
    }
}

impl PackageManager {
    pub fn new(options: PackageManagerOptions) -> Result<Self> {
        if options.local_bundle_directory.is_some() && options.catalog_url.is_some() {
            return Err(PackageError::Configuration(
                "choose either local_bundle_directory or catalog_url, not both".into(),
            ));
        }
        if options.local_bundle_directory.is_none() && options.trusted_keys.is_empty() {
            return Err(PackageError::Configuration(
                "at least one trusted catalog key is required".into(),
            ));
        }
        let installer = Installer::new(
            &options.components_directory,
            &options.state_directory,
            &options.target,
            options.limits.max_unpacked_bytes,
        );
        let downloader = Downloader::new(options.limits.clone(), &options.user_agent)?;
        Ok(Self {
            options,
            installer,
            downloader,
            catalog: Mutex::new(None),
            catalog_lock: tokio::sync::Mutex::new(()),
            operation_lock: tokio::sync::Mutex::new(()),
        })
    }

    pub fn options(&self) -> &PackageManagerOptions {
        &self.options
    }

    pub fn installer(&self) -> &Installer {
        &self.installer
    }

    fn catalog_state_path(&self) -> PathBuf {
        self.options.state_directory.join("catalog-state.json")
    }

    fn cached_catalog_path(&self) -> PathBuf {
        self.options.state_directory.join("catalog.json")
    }

    /// Finish or undo operations interrupted by a crash. Call once at
    /// supervisor start before any other package operation.
    pub async fn recover_interrupted(&self) -> Result<RecoveryReport> {
        let _guard = self.operation_lock.lock().await;
        let installer = self.installer.clone();
        let outcomes = blocking(move || installer.recover_interrupted()).await?;
        Ok(RecoveryReport {
            operations: outcomes
                .into_iter()
                .map(|(record, outcome)| RecoveredOperation {
                    operation_id: record.operation_id,
                    kind: record.kind,
                    package: record.package,
                    outcome,
                })
                .collect(),
        })
    }

    /// Download and verify the catalog, enforcing signature, expiry and
    /// sequence, then persist it as the last accepted catalog.
    pub async fn refresh_catalog(&self) -> Result<Arc<VerifiedCatalog>> {
        let _catalog_guard = self.catalog_lock.lock().await;
        if let Some(directory) = &self.options.local_bundle_directory {
            let verified = Arc::new(crate::local::LocalBundle::open(directory)?.catalog());
            *self.catalog.lock().expect("catalog lock") = Some(verified.clone());
            return Ok(verified);
        }
        let url = self
            .options
            .catalog_url
            .as_deref()
            .ok_or_else(|| PackageError::Configuration("no catalog_url configured".into()))?;
        let bytes = self.downloader.fetch_catalog(url).await?;
        let envelope = SignedCatalog::parse(&bytes)?;
        let state_path = self.catalog_state_path();
        let accepted = CatalogState::load(&state_path)?;
        let now = OffsetDateTime::now_utc();
        let verified = envelope.verify(&self.options.trusted_keys, now, accepted.as_ref())?;
        create_dir_all(&self.options.state_directory)?;
        write_atomic(&self.cached_catalog_path(), &bytes)?;
        verified.state(now).store(&state_path)?;
        let verified = Arc::new(verified);
        *self.catalog.lock().expect("catalog lock") = Some(verified.clone());
        Ok(verified)
    }

    /// The last accepted catalog from memory or disk. Its signature is
    /// re-checked; expiry is not, so it may be used for offline inspection
    /// but [`Self::fresh_catalog`] is used for planning.
    pub fn cached_catalog(&self) -> Result<Option<Arc<VerifiedCatalog>>> {
        if let Some(directory) = &self.options.local_bundle_directory {
            return Ok(Some(Arc::new(
                crate::local::LocalBundle::open(directory)?.catalog(),
            )));
        }
        if let Some(catalog) = self.catalog.lock().expect("catalog lock").clone() {
            return Ok(Some(catalog));
        }
        let path = self.cached_catalog_path();
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(PackageError::io(path, error)),
        };
        let envelope = SignedCatalog::parse(&bytes)?;
        envelope.verify_signature(&self.options.trusted_keys)?;
        let catalog = crate::catalog::Catalog::parse(envelope.catalog.as_bytes())?;
        let verified = Arc::new(VerifiedCatalog {
            catalog,
            key_id: envelope.key_id.clone(),
            sha256: crate::util::sha256_hex(envelope.catalog.as_bytes()),
        });
        *self.catalog.lock().expect("catalog lock") = Some(verified.clone());
        Ok(Some(verified))
    }

    /// Fetch current publication evidence for every plan. A cached catalog is
    /// for inspection only, never evidence that no newer publication exists.
    pub async fn fresh_catalog(&self) -> Result<Arc<VerifiedCatalog>> {
        self.refresh_catalog().await
    }

    /// Read a separately selected local bundle without changing the configured source.
    pub fn local_import_catalog(&self, directory: &Path) -> Result<Arc<VerifiedCatalog>> {
        Ok(Arc::new(
            crate::local::LocalImport::open(directory)?.catalog(),
        ))
    }

    pub fn inventory(&self) -> Result<Inventory> {
        self.installer.inventory()
    }

    /// Classify every known component as absent, installed, incompatible or
    /// damaged. Works offline with the cached catalog or none.
    pub async fn detect(&self, depth: DetectionDepth) -> Result<Vec<ComponentStatus>> {
        let catalog = self.cached_catalog().ok().flatten();
        let inventory = self.inventory()?;
        let components = self.options.components_directory.clone();
        let supervisor = self.options.supervisor_version.clone();
        let target = self.options.target.clone();
        blocking(move || {
            Ok(inventory::detect(
                &components,
                &inventory,
                catalog.as_deref().map(|verified| &verified.catalog),
                &supervisor,
                &target,
                depth,
            ))
        })
        .await
    }

    /// Plan installing `requested` (with mandatory and optionally essential
    /// packages) and their dependencies.
    pub async fn plan_install(
        &self,
        requested: Vec<(String, Option<VersionReq>)>,
        include_essential: bool,
        reinstall: Vec<String>,
    ) -> Result<Plan> {
        let catalog = self.fresh_catalog().await?;
        let request = ResolveRequest {
            channel: self.options.channel.clone(),
            requested,
            include_essential,
            upgrade: false,
            reinstall,
            supervisor_version: self.options.supervisor_version.clone(),
            target: self.options.target.clone(),
        };
        resolve::resolve(&catalog.catalog, &self.inventory()?, &request)
    }

    /// Plan updates of installed packages on the configured channel.
    pub async fn check_updates(&self) -> Result<Plan> {
        let catalog = self.refresh_catalog().await?;
        resolve::check_updates(
            &catalog.catalog,
            &self.inventory()?,
            &self.options.channel,
            &self.options.supervisor_version,
            &self.options.target,
        )
    }

    /// Execute a plan step by step: download, verify, stage, activate,
    /// commit. Stops at the first failure; the failing step is rolled back
    /// and earlier committed steps stay installed.
    pub async fn execute<G: ActivationGuard>(
        &self,
        plan: &Plan,
        guard: &G,
        progress: &(dyn Fn(ProgressEvent) + Send + Sync),
    ) -> Result<Vec<InstalledPackage>> {
        self.execute_cancellable(plan, guard, progress, &|| false)
            .await
    }

    pub async fn execute_cancellable<G: ActivationGuard>(
        &self,
        plan: &Plan,
        guard: &G,
        progress: &(dyn Fn(ProgressEvent) + Send + Sync),
        cancelled: &(dyn Fn() -> bool + Send + Sync),
    ) -> Result<Vec<InstalledPackage>> {
        self.execute_from(plan, guard, progress, cancelled, None, None)
            .await
    }

    /// Apply a plan from an explicitly selected local bundle. The caller owns
    /// the decision to trust that bundle and any restrictions on its contents.
    pub async fn execute_cancellable_from_local_import<G: ActivationGuard>(
        &self,
        directory: &Path,
        plan: &Plan,
        guard: &G,
        progress: &(dyn Fn(ProgressEvent) + Send + Sync),
        cancelled: &(dyn Fn() -> bool + Send + Sync),
    ) -> Result<Vec<InstalledPackage>> {
        self.execute_from(plan, guard, progress, cancelled, Some(directory), None)
            .await
    }

    /// Also bind execution to the exact import manifest selected by the caller.
    pub async fn execute_cancellable_from_local_import_checked<G: ActivationGuard>(
        &self,
        directory: &Path,
        expected_sha256: &str,
        plan: &Plan,
        guard: &G,
        progress: &(dyn Fn(ProgressEvent) + Send + Sync),
        cancelled: &(dyn Fn() -> bool + Send + Sync),
    ) -> Result<Vec<InstalledPackage>> {
        self.execute_from(
            plan,
            guard,
            progress,
            cancelled,
            Some(directory),
            Some(expected_sha256),
        )
        .await
    }

    async fn execute_from<G: ActivationGuard>(
        &self,
        plan: &Plan,
        guard: &G,
        progress: &(dyn Fn(ProgressEvent) + Send + Sync),
        cancelled: &(dyn Fn() -> bool + Send + Sync),
        import: Option<&Path>,
        expected_import_sha256: Option<&str>,
    ) -> Result<Vec<InstalledPackage>> {
        let _lock = self.operation_lock.lock().await;
        if cancelled() {
            return Err(PackageError::Cancelled);
        }
        let (catalog, local_directory) = match import
            .or(self.options.local_bundle_directory.as_deref())
        {
            Some(directory) => {
                let _catalog_guard = if import.is_none() {
                    Some(self.catalog_lock.lock().await)
                } else {
                    None
                };
                let (source_directory, catalog) = if import.is_some() {
                    let source = crate::local::LocalImport::open(directory)?;
                    if expected_import_sha256.is_some_and(|expected| source.sha256 != expected) {
                        return Err(PackageError::Verification(
                            "the selected local import changed since planning".into(),
                        ));
                    }
                    (source.directory.clone(), source.catalog())
                } else {
                    let source = crate::local::LocalBundle::open(directory)?;
                    (source.directory.clone(), source.catalog())
                };
                let catalog = Arc::new(catalog);
                if import.is_none() {
                    *self.catalog.lock().expect("catalog lock") = Some(catalog.clone());
                }
                (catalog, Some(source_directory))
            }
            None => (self.fresh_catalog().await?, None),
        };
        if catalog.catalog.sequence != plan.catalog_sequence
            || resolve::catalog_sha256(&catalog.catalog)? != plan.catalog_sha256
        {
            return Err(PackageError::Resolution(
                "package source changed since planning; plan the operation again".into(),
            ));
        }
        progress(ProgressEvent::PlanStarted {
            steps: plan.steps.len(),
            download_bytes: plan.download_bytes,
        });
        let mut installed = Vec::new();
        for (index, step) in plan.steps.iter().enumerate() {
            if cancelled() {
                return Err(PackageError::Cancelled);
            }
            progress(ProgressEvent::StepStarted {
                index,
                total: plan.steps.len(),
                id: step.id.clone(),
                version: step.version.clone(),
            });
            installed.push(
                self.execute_step(
                    &catalog,
                    local_directory.as_deref(),
                    step,
                    guard,
                    progress,
                    cancelled,
                )
                .await?,
            );
            progress(ProgressEvent::Committed {
                id: step.id.clone(),
                version: step.version.clone(),
            });
        }
        progress(ProgressEvent::PlanFinished);
        Ok(installed)
    }

    async fn execute_step<G: ActivationGuard>(
        &self,
        catalog: &VerifiedCatalog,
        local_directory: Option<&Path>,
        step: &PlanStep,
        guard: &G,
        progress: &(dyn Fn(ProgressEvent) + Send + Sync),
        cancelled: &(dyn Fn() -> bool + Send + Sync),
    ) -> Result<InstalledPackage> {
        let package = catalog
            .catalog
            .package(&step.id)
            .ok_or_else(|| PackageError::UnknownPackage(step.id.clone()))?
            .clone();
        let version = package
            .version(&step.version)
            .ok_or_else(|| {
                PackageError::Resolution(format!(
                    "{} {} is no longer in the catalog",
                    step.id, step.version
                ))
            })?
            .clone();
        if version
            .artifacts
            .get(&self.options.target)
            .is_none_or(|artifact| {
                artifact.sha256 != step.artifact.sha256 || artifact.size != step.artifact.size
            })
        {
            return Err(PackageError::Resolution(
                "artifact changed since planning; check updates again".into(),
            ));
        }
        let installer = self.installer.clone();
        let selection = step.selection;
        let pending = blocking({
            let installer = installer.clone();
            move || installer.begin_install(&package, &version, selection)
        })
        .await?;

        let id = step.id.clone();
        let report = |received: u64, total: u64| {
            progress(ProgressEvent::Downloading {
                id: id.clone(),
                received,
                total,
            })
        };
        let artifact = pending.artifact().clone();
        let destination = pending.artifact_path();
        let download = async {
            if let Some(directory) = local_directory {
                let directory = directory.to_path_buf();
                let artifact = artifact.clone();
                let destination = destination.clone();
                let limit = self.options.limits.max_artifact_bytes;
                let stop = Arc::new(AtomicBool::new(false));
                let worker_stop = Arc::clone(&stop);
                let (events, mut updates) = tokio::sync::mpsc::channel(16);
                let copy = blocking(move || {
                    crate::local::copy_artifact_cancellable(
                        &directory,
                        &artifact,
                        &destination,
                        limit,
                        &|received, total| {
                            let _ = events.try_send((received, total));
                        },
                        &|| worker_stop.load(Ordering::Relaxed),
                    )
                });
                tokio::pin!(copy);
                let mut updates_open = true;
                let mut check_cancel = tokio::time::interval(Duration::from_millis(100));
                loop {
                    tokio::select! {
                        result = &mut copy => {
                            if result.is_ok() {
                                report(step.artifact.size, step.artifact.size);
                            }
                            break result;
                        }
                        update = updates.recv(), if updates_open => match update {
                            Some((received, total)) => report(received, total),
                            None => updates_open = false,
                        },
                        _ = check_cancel.tick() => {
                            if cancelled() {
                                stop.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                }
            } else {
                self.downloader
                    .download_artifact(&artifact, &destination, &report)
                    .await
            }
        };
        let cancellation = async {
            loop {
                if cancelled() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        };
        let downloaded = if local_directory.is_some() {
            download.await
        } else {
            tokio::select! {
                result = download => result,
                _ = cancellation => Err(PackageError::Cancelled),
            }
        };
        if let Err(error) = downloaded {
            blocking({
                let installer = installer.clone();
                move || installer.abort_pending(pending)
            })
            .await?;
            return Err(error);
        }

        progress(ProgressEvent::Unpacking {
            id: step.id.clone(),
        });
        let staged = blocking({
            let installer = installer.clone();
            move || installer.stage(pending)
        })
        .await?;

        if cancelled() {
            blocking({
                let installer = installer.clone();
                move || installer.abort_staged(staged)
            })
            .await?;
            return Err(PackageError::Cancelled);
        }
        if let Err(error) = guard.before_activate(step).await {
            let _ = blocking({
                let installer = installer.clone();
                move || installer.abort_staged(staged)
            })
            .await;
            return Err(error);
        }
        progress(ProgressEvent::Activating {
            id: step.id.clone(),
        });
        let activated = blocking({
            let installer = installer.clone();
            move || installer.activate(staged)
        })
        .await;
        let activated = match activated {
            Ok(activated) => activated,
            Err(error) => {
                guard.rolled_back(step).await;
                return Err(error);
            }
        };
        if let Err(error) = guard.after_activate(step).await {
            blocking({
                let installer = installer.clone();
                move || installer.abort_activated(activated)
            })
            .await?;
            progress(ProgressEvent::RolledBack {
                id: step.id.clone(),
                reason: error.to_string(),
            });
            guard.rolled_back(step).await;
            return Err(PackageError::ActivationRejected(error.to_string()));
        }
        blocking(move || installer.commit(activated)).await
    }

    /// Preflight a rollback before application-specific runtime suspension.
    pub async fn validate_rollback(&self, id: &str) -> Result<()> {
        let _lock = self.operation_lock.lock().await;
        let installer = self.installer.clone();
        let id = id.to_owned();
        blocking(move || installer.validate_rollback(&id)).await
    }

    /// Switch a package back to its previous installed version.
    pub async fn rollback(&self, id: &str) -> Result<InstalledPackage> {
        let _lock = self.operation_lock.lock().await;
        let installer = self.installer.clone();
        let id = id.to_owned();
        blocking(move || installer.rollback(&id)).await
    }

    /// Restore the prior installation after an activation failure.
    pub async fn recover_previous(&self, id: &str) -> Result<InstalledPackage> {
        let _lock = self.operation_lock.lock().await;
        let installer = self.installer.clone();
        let id = id.to_owned();
        blocking(move || installer.recover_previous(&id)).await
    }

    /// Remove a package that is neither mandatory nor required by another
    /// installed package.
    pub async fn remove(&self, id: &str) -> Result<()> {
        let _lock = self.operation_lock.lock().await;
        let mandatory = self
            .cached_catalog()
            .ok()
            .flatten()
            .and_then(|catalog| catalog.catalog.package(id).map(|package| package.selection))
            .or_else(|| {
                self.inventory()
                    .ok()
                    .and_then(|inventory| inventory.get(id).map(|installed| installed.selection))
            })
            == Some(crate::catalog::Selection::Mandatory);
        if mandatory {
            return Err(PackageError::RemovalRefused {
                package: id.to_owned(),
                reason: "the package is mandatory".into(),
            });
        }
        let installer = self.installer.clone();
        let id = id.to_owned();
        blocking(move || installer.remove(&id)).await
    }
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| PackageError::Configuration(format!("blocking task failed: {error}")))?
}
